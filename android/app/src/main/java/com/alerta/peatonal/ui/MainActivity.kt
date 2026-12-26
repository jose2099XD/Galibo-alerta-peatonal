package com.alerta.peatonal.ui

import android.Manifest
import android.app.ActivityManager
import android.content.pm.PackageManager
import android.os.Bundle
import android.os.Debug
import android.os.SystemClock
import android.util.Log
import android.widget.Button
import android.widget.TextView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import com.alerta.peatonal.R
import com.alerta.peatonal.data.hardware.DeviceProfiler
import com.alerta.peatonal.data.vision.CameraController
import com.alerta.peatonal.data.vision.InferenceResult
import com.alerta.peatonal.data.vision.LiteRtDetector
import com.alerta.peatonal.domain.model.DeviceProfileResult
import java.util.concurrent.Executors

/**
 * Fase 1 (Gate 1): Pipeline continuo Cámara RGBA -> LiteRT Zero-Alloc en 4 GB RAM.
 * Valida Total PSS <= 155 MB, rotación vertical y ausencia de serrucho de GC.
 */
class MainActivity : AppCompatActivity() {

    private lateinit var tvStatus: TextView
    private lateinit var btnTogglePipeline: Button

    private val initExecutor = Executors.newSingleThreadExecutor()
    private var detector: LiteRtDetector? = null
    private var cameraController: CameraController? = null
    private var profileResult: DeviceProfileResult? = null
    private var modelAssetName: String? = null

    @Volatile
    private var isRunning = false
    private var frameCount = 0L
    private var lastUiUpdateMs = 0L

    private val requestCameraPermission = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        if (granted) {
            startPipeline()
        } else {
            tvStatus.text = "Permiso de cámara denegado. Habilítalo en Ajustes para Gate 1."
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        tvStatus = findViewById(R.id.tvStatus)
        btnTogglePipeline = findViewById(R.id.btnTogglePipeline)

        btnTogglePipeline.setOnClickListener {
            if (isRunning) {
                stopPipeline()
                tvStatus.text = "Pipeline detenido."
            } else {
                ensurePermissionAndStart()
            }
        }

        ensurePermissionAndStart()
    }

    private fun ensurePermissionAndStart() {
        val granted = ContextCompat.checkSelfPermission(
            this,
            Manifest.permission.CAMERA
        ) == PackageManager.PERMISSION_GRANTED

        if (granted) {
            startPipeline()
        } else {
            requestCameraPermission.launch(Manifest.permission.CAMERA)
        }
    }

    private fun startPipeline() {
        if (isRunning) return
        val modelAsset = resolveModelAsset()
        if (modelAsset == null) {
            tvStatus.text = buildString {
                appendLine("FALTA MODELO EN ASSETS")
                appendLine("Copia mock_320_int8.tflite o detector_320_int8.tflite")
                appendLine("en android/app/src/main/assets/")
            }
            return
        }

        modelAssetName = modelAsset
        isRunning = true
        tvStatus.text = "Perfilando hardware 4 GB RAM (2 vs 4 hilos)…"

        initExecutor.execute {
            try {
                val profiler = DeviceProfiler(applicationContext)
                val profile = profiler.profile(modelAsset)
                val det = LiteRtDetector(
                    context = applicationContext,
                    modelAssetPath = modelAsset,
                    numThreads = profile.optimalThreads
                )
                val cam = CameraController(
                    context = applicationContext,
                    detector = det,
                    initialIntervalMs = profile.selectedProfile.intervalMs,
                    onResult = { res, lensBlocked -> onInferenceFrame(res, lensBlocked) }
                )

                runOnUiThread {
                    if (!isRunning || isDestroyed) {
                        cam.stop()
                        det.close()
                        return@runOnUiThread
                    }
                    profileResult = profile
                    detector = det
                    cameraController = cam
                    cam.start(this) { err ->
                        tvStatus.text = "Error CameraX: ${err.message}"
                    }
                }
            } catch (e: Exception) {
                Log.e(TAG, "Error iniciando pipeline Fase 1", e)
                runOnUiThread {
                    isRunning = false
                    tvStatus.text = "Error init: ${e.javaClass.simpleName}: ${e.message}"
                }
            }
        }
    }

    private fun onInferenceFrame(result: InferenceResult, lensBlocked: Boolean) {
        frameCount++
        val now = SystemClock.elapsedRealtime()
        if (now - lastUiUpdateMs < UI_THROTTLE_MS) return
        lastUiUpdateMs = now

        val profile = profileResult ?: return
        val am = getSystemService(ACTIVITY_SERVICE) as ActivityManager
        val memInfo = ActivityManager.MemoryInfo()
        am.getMemoryInfo(memInfo)
        val pssMb = Debug.getPss() / 1024.0
        val availMb = memInfo.availMem / (1024L * 1024L)

        val topSummary = if (lensBlocked) {
            "LENTE CUBIERTO (inferencia pausada)"
        } else if (result.count > 0) {
            val d = result.detections[0]
            "cls=${d.classId} score=${"%.2f".format(d.score)} " +
                "[${"%.2f".format(d.x1)},${"%.2f".format(d.y1)}-${"%.2f".format(d.x2)},${"%.2f".format(d.y2)}]"
        } else {
            "Sin detecciones"
        }

        val text = buildString {
            appendLine("GATE 1 — PIPELINE ZERO-ALLOC ACTIVO")
            appendLine("Modelo: $modelAssetName | Frames: $frameCount")
            appendLine("Perfil: ${profile.selectedProfile} (${profile.optimalThreads}T, ${profile.selectedProfile.intervalMs}ms)")
            appendLine("Warmup: 2T=${"%.1f".format(profile.latency2ThreadsMs)}ms | 4T=${"%.1f".format(profile.latency4ThreadsMs)}ms")
            appendLine("PSS: ${"%.1f".format(pssMb)} MB | Avail: $availMb / ${profile.totalMemMb} MB")
            appendLine(
                "e2e=${"%.1f".format(result.totalMs)}ms " +
                    "(pre=${"%.1f".format(result.preprocessMs)}, " +
                    "inf=${"%.1f".format(result.inferMs)}, " +
                    "nms=${"%.1f".format(result.parseMs)})"
            )
            appendLine("Detecciones: ${result.count} | Top: $topSummary")
        }

        runOnUiThread {
            if (isRunning) {
                tvStatus.text = text
            }
        }
    }

    private fun stopPipeline() {
        isRunning = false
        cameraController?.stop()
        cameraController = null
        detector?.close()
        detector = null
    }

    override fun onDestroy() {
        stopPipeline()
        initExecutor.shutdown()
        super.onDestroy()
    }

    private fun resolveModelAsset(): String? {
        val list = assets.list("") ?: return null
        return when {
            list.contains(PROD_MODEL) -> PROD_MODEL
            list.contains(MOCK_MODEL) -> MOCK_MODEL
            else -> null
        }
    }

    companion object {
        private const val TAG = "Gate1"
        private const val UI_THROTTLE_MS = 500L
        private const val MOCK_MODEL = "mock_320_int8.tflite"
        private const val PROD_MODEL = "detector_320_int8.tflite"
    }
}
