package com.alerta.peatonal.data.vision

import android.content.Context
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CaptureRequest
import android.os.SystemClock
import android.util.Log
import android.util.Range
import android.util.Size
import androidx.annotation.OptIn
import androidx.camera.camera2.interop.Camera2Interop
import androidx.camera.camera2.interop.ExperimentalCamera2Interop
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.content.ContextCompat
import androidx.lifecycle.LifecycleOwner
import java.nio.ByteBuffer

/**
 * Controlador CameraX optimizado para 4 GB RAM:
 * - Salida RGBA_8888 con rotación nativa en libyuv (sin Bitmap en Java)
 * - Cap de FPS en hardware <= 15 FPS vía Camera2Interop para control térmico
 * - Detector de lente obstruido (64 píxeles) con histéresis de 3000 ms
 * - Cierre garantizado de ImageProxy en try/finally
 */
class CameraController(
    private val context: Context,
    private val detector: LiteRtDetector,
    initialIntervalMs: Long,
    private val onResult: (InferenceResult, Boolean) -> Unit
) {
    @Volatile
    var targetIntervalMs: Long = initialIntervalMs

    private var cameraProvider: ProcessCameraProvider? = null
    private var lastProcessedTimeMs: Long = 0L
    private var darkStartTimeMs: Long = 0L
    private var isLensBlocked: Boolean = false

    fun start(lifecycleOwner: LifecycleOwner, onError: (Throwable) -> Unit = {}) {
        val providerFuture = ProcessCameraProvider.getInstance(context)
        providerFuture.addListener({
            try {
                val provider = providerFuture.get()
                cameraProvider = provider
                bindAnalysis(provider, lifecycleOwner)
            } catch (t: Throwable) {
                Log.e(TAG, "Error iniciando CameraX: ${t.message}", t)
                onError(t)
            }
        }, ContextCompat.getMainExecutor(context))
    }

    fun stop() {
        cameraProvider?.unbindAll()
    }

    @OptIn(ExperimentalCamera2Interop::class)
    private fun bindAnalysis(provider: ProcessCameraProvider, lifecycleOwner: LifecycleOwner) {
        val resolutionSelector = ResolutionSelector.Builder()
            .setResolutionStrategy(
                ResolutionStrategy(
                    Size(TARGET_WIDTH, TARGET_HEIGHT),
                    ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER
                )
            )
            .build()

        val analysisBuilder = ImageAnalysis.Builder()
            .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
            .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
            .setOutputImageRotationEnabled(true)
            .setResolutionSelector(resolutionSelector)

        selectLowFpsRange()?.let { fpsRange ->
            Camera2Interop.Extender(analysisBuilder)
                .setCaptureRequestOption(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, fpsRange)
            Log.i(TAG, "Hardware ISP FPS cap aplicado: $fpsRange")
        }

        val imageAnalysis = analysisBuilder.build().apply {
            setAnalyzer(detector.inferenceExecutor) { imageProxy ->
                processFrame(imageProxy)
            }
        }

        provider.unbindAll()
        provider.bindToLifecycle(
            lifecycleOwner,
            CameraSelector.DEFAULT_BACK_CAMERA,
            imageAnalysis
        )
    }

    private fun processFrame(imageProxy: ImageProxy) {
        try {
            val nowMs = SystemClock.elapsedRealtime()
            if (nowMs - lastProcessedTimeMs < targetIntervalMs) {
                return
            }
            lastProcessedTimeMs = nowMs

            val plane = imageProxy.planes[0]
            val buffer = plane.buffer
            val width = imageProxy.width
            val height = imageProxy.height
            val rowStride = plane.rowStride
            val pixelStride = plane.pixelStride

            if (checkLensObstructed(buffer, width, height, rowStride, pixelStride, nowMs)) {
                val empty = InferenceResult(detections = emptyArray())
                onResult(empty, true)
                return
            }

            val result = detector.detectRgba(buffer, width, height, rowStride, pixelStride)
            onResult(result, false)
        } finally {
            imageProxy.close()
        }
    }

    /**
     * Muestrea 64 píxeles (cuadrícula 8x8) en < 0.05 ms sin asignaciones.
     * Si la luminancia media < 12 y la varianza < 10 durante >= 3000 ms, declara lente cubierto.
     */
    private fun checkLensObstructed(
        buffer: ByteBuffer,
        width: Int,
        height: Int,
        rowStride: Int,
        pixelStride: Int,
        nowMs: Long
    ): Boolean {
        if (width <= 0 || height <= 0) return false

        var sum = 0.0
        var sumSq = 0.0
        val stepX = (width / GRID_SIZE).coerceAtLeast(1)
        val stepY = (height / GRID_SIZE).coerceAtLeast(1)
        var samples = 0

        var y = stepY / 2
        while (y < height && samples < TOTAL_SAMPLES) {
            val rowBase = y * rowStride
            var x = stepX / 2
            while (x < width && samples < TOTAL_SAMPLES) {
                val idx = rowBase + x * pixelStride
                val r = buffer.get(idx).toInt() and 0xFF
                val g = buffer.get(idx + 1).toInt() and 0xFF
                val b = buffer.get(idx + 2).toInt() and 0xFF
                // Luminancia aproximada entera (BT.601 rápida)
                val luma = (r * 77 + g * 150 + b * 29) shr 8
                sum += luma
                sumSq += luma * luma
                samples++
                x += stepX
            }
            y += stepY
        }

        if (samples == 0) return false
        val mean = sum / samples
        val variance = (sumSq / samples) - (mean * mean)

        val currentlyDark = mean < DARK_LUMA_THRESHOLD && variance < DARK_VARIANCE_THRESHOLD
        if (currentlyDark) {
            if (darkStartTimeMs == 0L) {
                darkStartTimeMs = nowMs
            } else if (nowMs - darkStartTimeMs >= LENS_BLOCKED_HOLD_MS) {
                isLensBlocked = true
            }
        } else {
            darkStartTimeMs = 0L
            isLensBlocked = false
        }
        return isLensBlocked
    }

    private fun selectLowFpsRange(): Range<Int>? {
        return try {
            val camManager = context.getSystemService(Context.CAMERA_SERVICE) as CameraManager
            for (camId in camManager.cameraIdList) {
                val chars = camManager.getCameraCharacteristics(camId)
                val facing = chars.get(CameraCharacteristics.LENS_FACING)
                if (facing != CameraCharacteristics.LENS_FACING_BACK) continue

                val ranges = chars.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES)
                    ?: return null
                // Preferir el rango con límite superior <= 15 FPS; si no existe, el de menor techo
                val underCap = ranges.filter { it.upper <= MAX_HARDWARE_FPS }
                return (if (underCap.isNotEmpty()) underCap else ranges.toList())
                    .minWithOrNull(compareBy<Range<Int>> { it.upper }.thenBy { it.lower })
            }
            null
        } catch (e: Exception) {
            Log.w(TAG, "No se pudo consultar FPS hardware: ${e.message}")
            null
        }
    }

    companion object {
        private const val TAG = "CameraController"
        private const val TARGET_WIDTH = 480
        private const val TARGET_HEIGHT = 640
        private const val MAX_HARDWARE_FPS = 15
        private const val GRID_SIZE = 8
        private const val TOTAL_SAMPLES = 64
        private const val DARK_LUMA_THRESHOLD = 12.0
        private const val DARK_VARIANCE_THRESHOLD = 10.0
        private const val LENS_BLOCKED_HOLD_MS = 3000L
    }
}
