package com.alerta.peatonal.ui

import android.Manifest
import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.ServiceConnection
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.os.SystemClock
import android.provider.Settings
import android.view.KeyEvent
import android.view.MotionEvent
import android.view.View
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.TextView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import androidx.core.content.FileProvider
import androidx.core.view.ViewCompat
import androidx.core.view.accessibility.AccessibilityNodeInfoCompat
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.lifecycleScope
import androidx.lifecycle.repeatOnLifecycle
import com.alerta.peatonal.R
import com.alerta.peatonal.domain.model.SystemState
import com.alerta.peatonal.service.DetectionForegroundService
import com.alerta.peatonal.service.ServiceUiState
import kotlinx.coroutines.launch

/**
 * Interfaz Zero-UI WCAG AAA en XML nativo (sin Compose) compatible con TalkBack.
 *
 * - Bloque superior (60 %): INICIAR / PAUSAR
 * - Bloque inferior (40 %): MODO SILENCIO HÁPTICO
 * - Modo escudo tras 3 s activo: atenúa brillo a 0.01f, bloquea toques de ropa y
 *   permite pausar/reanudar con pulsación larga (>= 700 ms) de Volumen Abajo.
 */
class MainActivity : AppCompatActivity() {

    private lateinit var tvTelemetryStatus: TextView
    private lateinit var btnOpenSettings: Button
    private lateinit var btnPrimaryAction: Button
    private lateinit var btnSilentMode: Button
    private lateinit var shieldOverlay: View
    private lateinit var debugHotspot: View
    private lateinit var debugPanel: LinearLayout
    private lateinit var tvDebugMetrics: TextView
    private lateinit var etAmbientTemp: EditText
    private lateinit var btnApplyAmbient: Button
    private lateinit var btnExportCsv: Button
    private lateinit var btnCloseDebug: Button

    private var boundService: DetectionForegroundService? = null
    private var isBound = false
    private var isShielded = false
    private var volDownPressStartMs = 0L
    private var volDownHandledLongPress = false

    private val mainHandler = Handler(Looper.getMainLooper())
    private val activateShieldRunnable = Runnable { setShieldMode(true) }
    private val openDebugPanelRunnable = Runnable { showDebugPanel(true) }

    private val serviceConnection = object : ServiceConnection {
        override fun onServiceConnected(name: ComponentName?, service: IBinder?) {
            val binder = service as? DetectionForegroundService.LocalBinder ?: return
            val fgs = binder.getService()
            boundService = fgs
            isBound = true
            observeServiceState(fgs)
        }

        override fun onServiceDisconnected(name: ComponentName?) {
            boundService = null
            isBound = false
        }
    }

    private val requestPermissionsLauncher = registerForActivityResult(
        ActivityResultContracts.RequestMultiplePermissions()
    ) { results ->
        val cameraGranted = results[Manifest.permission.CAMERA] == true || hasCameraPermission()
        if (cameraGranted) {
            btnOpenSettings.visibility = View.GONE
            startAndBindDetectionService()
        } else {
            showPermissionBlockedGuidance()
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        tvTelemetryStatus = findViewById(R.id.tvTelemetryStatus)
        btnOpenSettings = findViewById(R.id.btnOpenSettings)
        btnPrimaryAction = findViewById(R.id.btnPrimaryAction)
        btnSilentMode = findViewById(R.id.btnSilentMode)
        shieldOverlay = findViewById(R.id.shieldOverlay)
        debugHotspot = findViewById(R.id.debugHotspot)
        debugPanel = findViewById(R.id.debugPanel)
        tvDebugMetrics = findViewById(R.id.tvDebugMetrics)
        etAmbientTemp = findViewById(R.id.etAmbientTemp)
        btnApplyAmbient = findViewById(R.id.btnApplyAmbient)
        btnExportCsv = findViewById(R.id.btnExportCsv)
        btnCloseDebug = findViewById(R.id.btnCloseDebug)

        setupAccessibilityActions()
        setupDebugPanelControls()

        btnPrimaryAction.setOnClickListener {
            onPrimaryActionPressed()
        }

        btnSilentMode.setOnClickListener {
            boundService?.toggleSilentHapticMode()
        }

        btnOpenSettings.setOnClickListener {
            val intent = Intent(
                Settings.ACTION_APPLICATION_DETAILS_SETTINGS,
                Uri.fromParts("package", packageName, null)
            )
            startActivity(intent)
        }

        // En modo escudo, ignorar toques accidentales simples de la ropa
        shieldOverlay.setOnClickListener { }

        bindService(
            Intent(this, DetectionForegroundService::class.java),
            serviceConnection,
            Context.BIND_AUTO_CREATE
        )
    }

    private fun setupAccessibilityActions() {
        ViewCompat.replaceAccessibilityAction(
            shieldOverlay,
            AccessibilityNodeInfoCompat.AccessibilityActionCompat.ACTION_CLICK,
            "Pausar o reanudar detección"
        ) { _, _ ->
            boundService?.togglePauseResume()
            true
        }
    }

    private fun onPrimaryActionPressed() {
        if (!hasCameraPermission()) {
            requestRequiredPermissions()
            return
        }
        val fgs = boundService
        if (fgs == null || fgs.uiState.value.systemState == SystemState.IDLE) {
            startAndBindDetectionService()
        } else {
            fgs.togglePauseResume()
        }
    }

    private fun startAndBindDetectionService() {
        val intent = Intent(this, DetectionForegroundService::class.java)
            .setAction(DetectionForegroundService.ACTION_START)
        ContextCompat.startForegroundService(this, intent)
        boundService?.startDetection()
    }

    private fun observeServiceState(fgs: DetectionForegroundService) {
        lifecycleScope.launch {
            repeatOnLifecycle(Lifecycle.State.STARTED) {
                fgs.uiState.collect { ui ->
                    renderUiState(ui)
                }
            }
        }
    }

    private fun renderUiState(ui: ServiceUiState) {
        val isActive = ui.systemState == SystemState.ACTIVE_BALANCED ||
            ui.systemState == SystemState.ACTIVE_CONSERVATIVE ||
            ui.systemState == SystemState.ACTIVE_SURVIVAL ||
            ui.systemState == SystemState.LENS_BLOCKED ||
            ui.systemState == SystemState.WARMING_UP

        when (ui.systemState) {
            SystemState.IDLE -> {
                btnPrimaryAction.setText(R.string.btn_start)
                ViewCompat.setStateDescription(btnPrimaryAction, "Detenido")
                scheduleShield(false)
            }
            SystemState.PAUSED -> {
                btnPrimaryAction.setText(R.string.btn_resume)
                ViewCompat.setStateDescription(btnPrimaryAction, "En pausa")
                scheduleShield(false)
            }
            else -> {
                btnPrimaryAction.setText(R.string.btn_pause)
                ViewCompat.setStateDescription(btnPrimaryAction, "Activo en ${ui.systemState}")
                scheduleShield(true)
            }
        }

        if (ui.isSilentHapticMode) {
            btnSilentMode.setText(R.string.btn_silent_on)
            ViewCompat.setStateDescription(btnSilentMode, "Silencio háptico activado")
        } else {
            btnSilentMode.setText(R.string.btn_silent_off)
            ViewCompat.setStateDescription(btnSilentMode, "Silencio háptico desactivado")
        }

        val alertStr = ui.lastAlert?.let {
            "${it.level} ${it.className} (${it.sector})"
        } ?: "Ninguna"

        tvTelemetryStatus.text = if (ui.errorMessage != null) {
            ui.errorMessage
        } else if (!isActive && ui.systemState == SystemState.IDLE) {
            getString(R.string.status_idle)
        } else {
            buildString {
                appendLine("Estado: ${ui.systemState} | Perfil: ${ui.profile.intervalMs}ms")
                appendLine(
                    "PSS: ${"%.1f".format(ui.lastPssMb)} MB | Avail: ${ui.availMemMb} MB | " +
                        "Temp: ${"%.1f".format(ui.batteryTempC)} °C"
                )
                append("e2e: ${"%.1f".format(ui.lastE2eMs)} ms | Frames: ${ui.frameCount} | Alerta: $alertStr")
            }
        }

        if (debugPanel.visibility == View.VISIBLE) {
            tvDebugMetrics.text = buildString {
                appendLine("FPS: ${"%.2f".format(ui.fps)} | infer: ${"%.1f".format(ui.lastInferMs)} ms | e2e: ${"%.1f".format(ui.lastE2eMs)} ms")
                appendLine("PSS: ${"%.1f".format(ui.lastPssMb)} MB | Avail: ${ui.availMemMb} MB")
                appendLine("Estado: ${ui.systemState} | Perfil: ${ui.profile} (${ui.threads}T)")
                append("Térmico: ${ui.thermalStatus} | Batt: ${"%.1f".format(ui.batteryTempC)} °C | Amb: ${"%.1f".format(ui.ambientTempC)} °C")
            }
        }
    }

    private fun setupDebugPanelControls() {
        debugHotspot.setOnTouchListener { _, event ->
            when (event.actionMasked) {
                MotionEvent.ACTION_DOWN -> {
                    mainHandler.postDelayed(openDebugPanelRunnable, DEBUG_HOLD_MS)
                    true
                }
                MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                    mainHandler.removeCallbacks(openDebugPanelRunnable)
                    true
                }
                else -> false
            }
        }

        btnApplyAmbient.setOnClickListener {
            val parsed = etAmbientTemp.text.toString().toFloatOrNull()
            if (parsed != null) {
                boundService?.setAmbientTempC(parsed)
            }
        }

        btnExportCsv.setOnClickListener {
            exportTelemetryCsv()
        }

        btnCloseDebug.setOnClickListener {
            showDebugPanel(false)
        }
    }

    private fun showDebugPanel(show: Boolean) {
        debugPanel.visibility = if (show) View.VISIBLE else View.GONE
        if (show) {
            setShieldMode(false)
        }
    }

    private fun exportTelemetryCsv() {
        val file = boundService?.prepareTelemetryCsvForExport() ?: return
        val uri = FileProvider.getUriForFile(this, "${packageName}.fileprovider", file)
        val shareIntent = Intent(Intent.ACTION_SEND).apply {
            type = "text/csv"
            putExtra(Intent.EXTRA_STREAM, uri)
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
        startActivity(Intent.createChooser(shareIntent, "Exportar telemetría CSV"))
    }

    private fun scheduleShield(enable: Boolean) {
        mainHandler.removeCallbacks(activateShieldRunnable)
        if (enable) {
            if (!isShielded) {
                mainHandler.postDelayed(activateShieldRunnable, SHIELD_DELAY_MS)
            }
        } else {
            setShieldMode(false)
        }
    }

    private fun setShieldMode(enabled: Boolean) {
        isShielded = enabled
        shieldOverlay.visibility = if (enabled) View.VISIBLE else View.GONE
        val lp = window.attributes
        lp.screenBrightness = if (enabled) SHIELD_BRIGHTNESS else -1f
        window.attributes = lp
    }

    override fun onKeyDown(keyCode: Int, event: KeyEvent?): Boolean {
        if (keyCode == KeyEvent.KEYCODE_VOLUME_DOWN && boundService != null) {
            if (event?.repeatCount == 0) {
                volDownPressStartMs = SystemClock.elapsedRealtime()
                volDownHandledLongPress = false
            } else if (!volDownHandledLongPress &&
                (SystemClock.elapsedRealtime() - volDownPressStartMs) >= VOL_DOWN_LONG_PRESS_MS
            ) {
                volDownHandledLongPress = true
                boundService?.togglePauseResume()
            }
            return true
        }
        return super.onKeyDown(keyCode, event)
    }

    override fun onKeyUp(keyCode: Int, event: KeyEvent?): Boolean {
        if (keyCode == KeyEvent.KEYCODE_VOLUME_DOWN && boundService != null) {
            if (!volDownHandledLongPress &&
                (SystemClock.elapsedRealtime() - volDownPressStartMs) >= VOL_DOWN_LONG_PRESS_MS
            ) {
                boundService?.togglePauseResume()
            }
            volDownPressStartMs = 0L
            volDownHandledLongPress = false
            return true
        }
        return super.onKeyUp(keyCode, event)
    }

    private fun hasCameraPermission(): Boolean =
        ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) ==
            PackageManager.PERMISSION_GRANTED

    private fun requestRequiredPermissions() {
        val perms = mutableListOf(Manifest.permission.CAMERA)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            perms.add(Manifest.permission.POST_NOTIFICATIONS)
        }
        requestPermissionsLauncher.launch(perms.toTypedArray())
    }

    private fun showPermissionBlockedGuidance() {
        val permanentlyDenied =
            !ActivityCompat.shouldShowRequestPermissionRationale(this, Manifest.permission.CAMERA)
        if (permanentlyDenied) {
            tvTelemetryStatus.text =
                "Permiso de cámara denegado permanentemente. Ábrelo en Ajustes > Permisos > Cámara."
            btnOpenSettings.visibility = View.VISIBLE
        } else {
            tvTelemetryStatus.text = "Se requiere permiso de cámara para detectar obstáculos."
        }
    }

    override fun onDestroy() {
        mainHandler.removeCallbacks(activateShieldRunnable)
        mainHandler.removeCallbacks(openDebugPanelRunnable)
        if (isBound) {
            unbindService(serviceConnection)
            isBound = false
        }
        super.onDestroy()
    }

    companion object {
        private const val SHIELD_DELAY_MS = 3000L
        private const val SHIELD_BRIGHTNESS = 0.01f
        private const val VOL_DOWN_LONG_PRESS_MS = 700L
        private const val DEBUG_HOLD_MS = 5000L
    }
}
