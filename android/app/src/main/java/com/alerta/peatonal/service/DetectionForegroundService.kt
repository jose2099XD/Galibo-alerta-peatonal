package com.alerta.peatonal.service

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraManager
import android.os.Binder
import android.os.Build
import android.os.Debug
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.os.PowerManager
import android.os.SystemClock
import android.util.Log
import androidx.core.app.NotificationCompat
import androidx.core.app.ServiceCompat
import androidx.lifecycle.LifecycleService
import com.alerta.peatonal.R
import com.alerta.peatonal.data.feedback.SensoryDispatcher
import com.alerta.peatonal.data.hardware.DeviceHealthMonitor
import com.alerta.peatonal.data.hardware.DeviceProfiler
import com.alerta.peatonal.data.telemetry.CsvTelemetryLogger
import com.alerta.peatonal.data.vision.CameraController
import com.alerta.peatonal.data.vision.InferenceResult
import com.alerta.peatonal.data.vision.LiteRtDetector
import com.alerta.peatonal.domain.AdaptiveGovernor
import com.alerta.peatonal.domain.GovernorDecision
import com.alerta.peatonal.domain.SpatialRiskEvaluator
import com.alerta.peatonal.domain.model.DeviceProfileResult
import com.alerta.peatonal.domain.model.PerformanceProfile
import com.alerta.peatonal.domain.model.SpatialAlert
import com.alerta.peatonal.domain.model.SystemState
import com.alerta.peatonal.domain.model.ThermalStatusLevel
import com.alerta.peatonal.ui.MainActivity
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import java.io.File
import java.util.concurrent.Executors

data class ServiceUiState(
    val systemState: SystemState = SystemState.IDLE,
    val profile: PerformanceProfile = PerformanceProfile.ACTIVE_CONSERVATIVE,
    val isSilentHapticMode: Boolean = false,
    val modelAsset: String? = null,
    val profileResult: DeviceProfileResult? = null,
    val threads: Int = 2,
    val fps: Double = 0.0,
    val lastInferMs: Double = 0.0,
    val lastE2eMs: Double = 0.0,
    val lastPssMb: Double = 0.0,
    val availMemMb: Long = 0L,
    val batteryTempC: Float = 0f,
    val ambientTempC: Float = 25.0f,
    val thermalStatus: ThermalStatusLevel = ThermalStatusLevel.NONE,
    val lastAlert: SpatialAlert? = null,
    val frameCount: Long = 0L,
    val errorMessage: String? = null
)

/**
 * Servicio en primer plano (foregroundServiceType="camera") que mantiene vivos
 * la cámara, LiteRT y el gobernador térmico/RAM incluso con pantalla bloqueada o llamadas.
 */
class DetectionForegroundService : LifecycleService() {

    inner class LocalBinder : Binder() {
        fun getService(): DetectionForegroundService = this@DetectionForegroundService
    }

    private val binder = LocalBinder()
    private val _uiState = MutableStateFlow(ServiceUiState())
    val uiState: StateFlow<ServiceUiState> = _uiState.asStateFlow()

    private val initExecutor = Executors.newSingleThreadExecutor()
    private val mainHandler = Handler(Looper.getMainLooper())

    private val governor = AdaptiveGovernor()
    private var sensoryDispatcher: SensoryDispatcher? = null
    private var healthMonitor: DeviceHealthMonitor? = null
    private var telemetryLogger: CsvTelemetryLogger? = null
    private var detector: LiteRtDetector? = null
    private var cameraController: CameraController? = null
    private var riskEvaluator: SpatialRiskEvaluator? = null
    private var wakeLock: PowerManager.WakeLock? = null

    private var frameCount = 0L
    private var lastFrameDeliveredMs = 0L
    private var prevFrameMs = 0L
    private var smoothedFps = 0.0
    private var cameraStartedMs = 0L
    @Volatile
    private var ambientTempC = 25.0f
    private var activeThreads = 2

    private val watchdogRunnable = object : Runnable {
        override fun run() {
            val st = governor.state
            val isActive = st == SystemState.ACTIVE_BALANCED ||
                st == SystemState.ACTIVE_CONSERVATIVE ||
                st == SystemState.ACTIVE_SURVIVAL
            if (isActive && cameraStartedMs > 0L) {
                val now = SystemClock.elapsedRealtime()
                val refTime = maxOf(lastFrameDeliveredMs, cameraStartedMs)
                if (now - refTime > FRAME_WATCHDOG_MS) {
                    Log.w(TAG, "Watchdog: sin frames por > ${FRAME_WATCHDOG_MS}ms. Pausando.")
                    applyDecision(governor.onPauseRequested())
                    sensoryDispatcher?.playModoPausa(watchdogTripleVibration = true)
                    cameraController?.stop()
                }
            }
            if (st != SystemState.IDLE) {
                mainHandler.postDelayed(this, WATCHDOG_POLL_MS)
            }
        }
    }

    override fun onCreate() {
        super.onCreate()
        createNotificationChannel()
        sensoryDispatcher = SensoryDispatcher(this)
        telemetryLogger = CsvTelemetryLogger(this)
        healthMonitor = DeviceHealthMonitor(
            context = this,
            onThermalChanged = { thermal, tempC ->
                val decision = governor.onThermalUpdate(thermal, tempC)
                applyDecision(decision, tempC = tempC)
            },
            onMemoryChanged = { pressure, availMb ->
                val decision = governor.onMemoryUpdate(pressure, availMb)
                applyDecision(decision, availMb = availMb)
            }
        )
    }

    override fun onBind(intent: Intent): IBinder {
        super.onBind(intent)
        return binder
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        super.onStartCommand(intent, flags, startId)
        when (intent?.action) {
            ACTION_PAUSE_RESUME -> togglePauseResume()
            ACTION_STOP -> stopDetection()
            ACTION_START, null -> startDetection()
        }
        return START_STICKY
    }

    fun startDetection() {
        if (governor.state != SystemState.IDLE && governor.state != SystemState.PAUSED) return
        if (governor.state == SystemState.PAUSED) {
            resumeDetection()
            return
        }

        val modelAsset = resolveModelAsset()
        if (modelAsset == null) {
            _uiState.value = _uiState.value.copy(
                errorMessage = "Falta mock_320_int8.tflite o detector_320_int8.tflite en assets/"
            )
            return
        }

        promoteToForeground("Iniciando detección peatonal…")
        acquireWakeLock()

        applyDecision(governor.onStart())
        _uiState.value = _uiState.value.copy(modelAsset = modelAsset, errorMessage = null)

        initExecutor.execute {
            try {
                val profiler = DeviceProfiler(applicationContext)
                val profile = profiler.profile(modelAsset)
                val det = LiteRtDetector(applicationContext, modelAsset, profile.optimalThreads)
                val kFov = readBackCameraFovFactor()
                val evaluator = SpatialRiskEvaluator(det.resolvedContract, kFov)

                val cam = CameraController(
                    context = applicationContext,
                    detector = det,
                    initialIntervalMs = profile.selectedProfile.intervalMs,
                    onResult = { res, lensBlocked -> onFrameAnalyzed(res, lensBlocked) }
                )

                mainHandler.post {
                    detector = det
                    riskEvaluator = evaluator
                    cameraController = cam
                    activeThreads = profile.optimalThreads
                    healthMonitor?.start()

                    val decision = governor.onWarmupComplete(profile)
                    applyDecision(decision, profileResult = profile)

                    cameraStartedMs = SystemClock.elapsedRealtime()
                    lastFrameDeliveredMs = cameraStartedMs
                    cam.start(this@DetectionForegroundService) { err ->
                        Log.e(TAG, "Error CameraX en FGS: ${err.message}", err)
                        _uiState.value = _uiState.value.copy(errorMessage = "Error cámara: ${err.message}")
                        stopDetection()
                    }
                    sensoryDispatcher?.playModoActivo()
                    mainHandler.removeCallbacks(watchdogRunnable)
                    mainHandler.postDelayed(watchdogRunnable, WATCHDOG_POLL_MS)
                }
            } catch (e: Exception) {
                Log.e(TAG, "Error inicializando servicio", e)
                mainHandler.post {
                    _uiState.value = _uiState.value.copy(errorMessage = "Error init: ${e.message}")
                    stopDetection()
                }
            }
        }
    }

    fun togglePauseResume() {
        when (governor.state) {
            SystemState.PAUSED -> resumeDetection()
            SystemState.IDLE -> startDetection()
            else -> pauseDetection()
        }
    }

    fun pauseDetection() {
        if (governor.state == SystemState.IDLE || governor.state == SystemState.PAUSED) return
        applyDecision(governor.onPauseRequested())
        cameraController?.stop()
        riskEvaluator?.reset()
        sensoryDispatcher?.playModoPausa(watchdogTripleVibration = false)
        releaseWakeLock()
    }

    fun resumeDetection() {
        if (governor.state != SystemState.PAUSED) return
        acquireWakeLock()
        applyDecision(governor.onResumeRequested())
        cameraStartedMs = SystemClock.elapsedRealtime()
        lastFrameDeliveredMs = cameraStartedMs
        cameraController?.start(this)
        sensoryDispatcher?.playModoActivo()
        mainHandler.removeCallbacks(watchdogRunnable)
        mainHandler.postDelayed(watchdogRunnable, WATCHDOG_POLL_MS)
    }

    fun toggleSilentHapticMode(): Boolean {
        val dispatcher = sensoryDispatcher ?: return false
        val next = !dispatcher.isSilentHapticMode
        dispatcher.isSilentHapticMode = next
        _uiState.value = _uiState.value.copy(isSilentHapticMode = next)
        return next
    }

    fun setAmbientTempC(tempC: Float) {
        ambientTempC = tempC
        _uiState.value = _uiState.value.copy(ambientTempC = tempC)
    }

    fun prepareTelemetryCsvForExport(): File? {
        val logger = telemetryLogger ?: return null
        logger.flushBlocking()
        return logger.getLogFile().takeIf { it.exists() }
    }

    fun stopDetection() {
        mainHandler.removeCallbacks(watchdogRunnable)
        applyDecision(governor.onStopRequested())
        cameraController?.stop()
        cameraController = null
        detector?.close()
        detector = null
        riskEvaluator = null
        healthMonitor?.close()
        telemetryLogger?.flushAsync()
        releaseWakeLock()
        ServiceCompat.stopForeground(this, ServiceCompat.STOP_FOREGROUND_REMOVE)
        stopSelf()
    }

    private fun onFrameAnalyzed(result: InferenceResult, lensBlocked: Boolean) {
        val nowMs = SystemClock.elapsedRealtime()
        if (prevFrameMs > 0L && nowMs > prevFrameMs) {
            val instFps = 1000.0 / (nowMs - prevFrameMs).toDouble()
            smoothedFps = if (smoothedFps == 0.0) instFps else (0.8 * smoothedFps + 0.2 * instFps)
        }
        prevFrameMs = nowMs
        lastFrameDeliveredMs = nowMs
        frameCount++

        val prevState = governor.state
        val decision = governor.onLensBlockedChanged(lensBlocked)
        if (decision.state != prevState) {
            mainHandler.post { applyDecision(decision) }
        }

        if (lensBlocked) {
            sensoryDispatcher?.playCamaraCubiertaIfDue()
            return
        }

        val alert = riskEvaluator?.evaluate(result.detections, result.count)
        if (alert != null) {
            sensoryDispatcher?.dispatchAlert(alert)
        }

        val pssMb = Debug.getPss() / 1024.0
        val totalRamMb = healthMonitor?.readTotalMemMb() ?: 0L
        val availMb = healthMonitor?.readAvailMemMb() ?: 0L
        val tempC = healthMonitor?.currentTemperatureC() ?: 0f
        val thermalStatus = healthMonitor?.currentThermalLevel() ?: ThermalStatusLevel.NONE
        val battPct = healthMonitor?.currentBatteryPercent() ?: -1

        telemetryLogger?.record(
            timestampMs = System.currentTimeMillis(),
            totalRamMb = totalRamMb,
            availRamMb = availMb,
            pssMb = pssMb,
            ambientC = ambientTempC,
            state = decision.state,
            threads = activeThreads,
            fps = smoothedFps,
            inferMs = result.inferMs,
            e2eMs = result.totalMs,
            battC = tempC,
            thermalStatus = thermalStatus,
            battPct = battPct,
            topClass = alert?.className,
            metric = alert?.normalizedMetric ?: 0f,
            sector = alert?.sector,
            zone = alert?.level,
            alertEmitted = alert != null
        )

        _uiState.value = _uiState.value.copy(
            systemState = decision.state,
            profile = decision.profile,
            threads = activeThreads,
            fps = smoothedFps,
            lastInferMs = result.inferMs,
            lastE2eMs = result.totalMs,
            lastPssMb = pssMb,
            availMemMb = availMb,
            batteryTempC = tempC,
            ambientTempC = ambientTempC,
            thermalStatus = thermalStatus,
            lastAlert = alert,
            frameCount = frameCount
        )
    }

    private fun applyDecision(
        decision: GovernorDecision,
        profileResult: DeviceProfileResult? = null,
        tempC: Float? = null,
        availMb: Long? = null
    ) {
        cameraController?.targetIntervalMs = decision.profile.intervalMs
        if (decision.shouldFlushTelemetry) {
            telemetryLogger?.flushAsync()
        }
        val curr = _uiState.value
        _uiState.value = curr.copy(
            systemState = decision.state,
            profile = decision.profile,
            threads = activeThreads,
            profileResult = profileResult ?: curr.profileResult,
            batteryTempC = tempC ?: curr.batteryTempC,
            availMemMb = availMb ?: curr.availMemMb,
            thermalStatus = healthMonitor?.currentThermalLevel() ?: curr.thermalStatus
        )
        updateNotification(decision.state)
    }

    private fun readBackCameraFovFactor(): Float {
        return try {
            val cm = getSystemService(Context.CAMERA_SERVICE) as CameraManager
            for (id in cm.cameraIdList) {
                val chars = cm.getCameraCharacteristics(id)
                if (chars.get(CameraCharacteristics.LENS_FACING) != CameraCharacteristics.LENS_FACING_BACK) continue
                val focals = chars.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)
                val sensor = chars.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE)
                return SpatialRiskEvaluator.computeFovFactor(focals?.firstOrNull(), sensor?.height)
            }
            1.0f
        } catch (_: Exception) {
            1.0f
        }
    }

    private fun promoteToForeground(text: String) {
        val notification = buildNotification(text)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            ServiceCompat.startForeground(
                this,
                NOTIFICATION_ID,
                notification,
                ServiceInfo.FOREGROUND_SERVICE_TYPE_CAMERA
            )
        } else {
            startForeground(NOTIFICATION_ID, notification)
        }
    }

    private fun updateNotification(state: SystemState) {
        if (state == SystemState.IDLE) return
        val nm = getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
        nm.notify(NOTIFICATION_ID, buildNotification("Estado: $state"))
    }

    private fun buildNotification(statusText: String): Notification {
        val openIntent = PendingIntent.getActivity(
            this,
            0,
            Intent(this, MainActivity::class.java),
            PendingIntent.FLAG_IMMUTABLE
        )
        val pauseIntent = PendingIntent.getService(
            this,
            1,
            Intent(this, DetectionForegroundService::class.java).setAction(ACTION_PAUSE_RESUME),
            PendingIntent.FLAG_IMMUTABLE
        )
        return NotificationCompat.Builder(this, CHANNEL_ID)
            .setContentTitle(getString(R.string.app_name))
            .setContentText(statusText)
            .setSmallIcon(android.R.drawable.ic_menu_camera)
            .setContentIntent(openIntent)
            .addAction(0, "Pausar / Reanudar", pauseIntent)
            .setOngoing(true)
            .setSilent(true)
            .build()
    }

    private fun createNotificationChannel() {
        val nm = getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
        val channel = NotificationChannel(
            CHANNEL_ID,
            "Detección Peatonal Activa",
            NotificationManager.IMPORTANCE_LOW
        ).apply {
            description = "Mantiene activa la cámara y alertas de proximidad"
            setShowBadge(false)
        }
        nm.createNotificationChannel(channel)
    }

    private fun acquireWakeLock() {
        if (wakeLock?.isHeld == true) return
        val pm = getSystemService(Context.POWER_SERVICE) as PowerManager
        wakeLock = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "AlertaPeatonal::DetectionLock").apply {
            acquire(WAKE_LOCK_TIMEOUT_MS)
        }
    }

    private fun releaseWakeLock() {
        runCatching {
            if (wakeLock?.isHeld == true) {
                wakeLock?.release()
            }
        }
        wakeLock = null
    }

    private fun resolveModelAsset(): String? {
        val list = assets.list("") ?: return null
        return when {
            list.contains(PROD_MODEL) -> PROD_MODEL
            list.contains(MOCK_MODEL) -> MOCK_MODEL
            else -> null
        }
    }

    override fun onDestroy() {
        mainHandler.removeCallbacks(watchdogRunnable)
        cameraController?.stop()
        detector?.close()
        healthMonitor?.close()
        telemetryLogger?.close()
        sensoryDispatcher?.close()
        releaseWakeLock()
        initExecutor.shutdown()
        super.onDestroy()
    }

    companion object {
        private const val TAG = "DetectionFGS"
        private const val CHANNEL_ID = "alerta_peatonal_service"
        private const val NOTIFICATION_ID = 1001
        private const val WATCHDOG_POLL_MS = 500L
        private const val FRAME_WATCHDOG_MS = 1500L
        private const val WAKE_LOCK_TIMEOUT_MS = 2 * 60 * 60 * 1000L

        private const val MOCK_MODEL = "mock_320_int8.tflite"
        private const val PROD_MODEL = "detector_320_int8.tflite"

        const val ACTION_START = "com.alerta.peatonal.ACTION_START"
        const val ACTION_PAUSE_RESUME = "com.alerta.peatonal.ACTION_PAUSE_RESUME"
        const val ACTION_STOP = "com.alerta.peatonal.ACTION_STOP"
    }
}
