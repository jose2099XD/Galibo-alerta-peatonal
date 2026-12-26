package com.alerta.peatonal.data.hardware

import android.app.ActivityManager
import android.content.Context
import android.os.SystemClock
import android.util.Log
import com.alerta.peatonal.domain.model.DeviceProfileResult
import com.alerta.peatonal.domain.model.PerformanceProfile
import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.CompiledModel
import java.io.File

/**
 * Perfilador de arranque para hardware de 4 GB RAM (Gama Baja-A vs Gama Baja-B).
 *
 * Mide la memoria disponible real y ejecuta 3 inferencias de calentamiento con
 * 2 vs 4 hilos en XNNPACK, cerrando inmediatamente la instancia descartada para no
 * duplicar RAM nativa.
 */
class DeviceProfiler(private val context: Context) {

    fun profile(modelAssetPath: String, inputSize: Int = DEFAULT_INPUT_SIZE): DeviceProfileResult {
        val am = context.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager
        val memInfo = ActivityManager.MemoryInfo()
        am.getMemoryInfo(memInfo)

        val totalMb = memInfo.totalMem / BYTES_PER_MB
        val availMb = memInfo.availMem / BYTES_PER_MB
        val thresholdMb = memInfo.threshold / BYTES_PER_MB

        val dummyInput = FloatArray(inputSize * inputSize * 3)
        val cacheFile = File(context.cacheDir, XNNPACK_CACHE_FILENAME).absolutePath

        val lat2 = measureWarmupMedianMs(modelAssetPath, numThreads = 2, cacheFile, dummyInput)
        val lat4 = measureWarmupMedianMs(modelAssetPath, numThreads = 4, cacheFile, dummyInput)

        val optimalThreads = if (lat4 < lat2 * 0.92) 4 else 2
        val bestLatency = if (optimalThreads == 4) lat4 else lat2

        val selectedProfile = when {
            memInfo.lowMemory || availMb < SURVIVAL_AVAIL_MB -> PerformanceProfile.ACTIVE_SURVIVAL
            bestLatency <= BALANCED_LATENCY_THRESHOLD_MS -> PerformanceProfile.ACTIVE_BALANCED
            else -> PerformanceProfile.ACTIVE_CONSERVATIVE
        }

        val result = DeviceProfileResult(
            totalMemMb = totalMb,
            availMemMb = availMb,
            lowMemThresholdMb = thresholdMb,
            isLowMemory = memInfo.lowMemory,
            selectedProfile = selectedProfile,
            optimalThreads = optimalThreads,
            latency2ThreadsMs = lat2,
            latency4ThreadsMs = lat4
        )

        Log.i(
            TAG,
            "Perfilado: ${result.selectedProfile} | threads=${result.optimalThreads} | " +
                "2T=${"%.1f".format(lat2)}ms, 4T=${"%.1f".format(lat4)}ms | " +
                "avail=${availMb}/${totalMb}MB (thr=${thresholdMb}MB)"
        )
        return result
    }

    private fun measureWarmupMedianMs(
        modelAssetPath: String,
        numThreads: Int,
        cachePath: String,
        dummyInput: FloatArray
    ): Double {
        var model: CompiledModel? = null
        return try {
            val options = CompiledModel.Options(Accelerator.CPU).apply {
                cpuOptions = CompiledModel.CpuOptions(
                    numThreads = numThreads,
                    xnnPackWeightCachePath = cachePath
                )
            }
            model = CompiledModel.create(context.assets, modelAssetPath, options)

            val inputBuffers = model.createInputBuffers()
            val outputBuffers = model.createOutputBuffers()
            val latencies = DoubleArray(WARMUP_RUNS)

            try {
                for (i in 0 until WARMUP_RUNS) {
                    inputBuffers[0].writeFloat(dummyInput)
                    val t0 = SystemClock.elapsedRealtimeNanos()
                    model.run(inputBuffers, outputBuffers)
                    latencies[i] = (SystemClock.elapsedRealtimeNanos() - t0) / 1_000_000.0
                }
            } finally {
                inputBuffers.forEach { it.close() }
                outputBuffers.forEach { it.close() }
            }

            latencies.sort()
            latencies[WARMUP_RUNS / 2]
        } catch (e: Exception) {
            Log.w(TAG, "Fallo en warmup con $numThreads hilos: ${e.message}")
            Double.MAX_VALUE
        } finally {
            model?.close()
        }
    }

    companion object {
        private const val TAG = "DeviceProfiler"
        private const val DEFAULT_INPUT_SIZE = 320
        private const val WARMUP_RUNS = 3
        private const val BYTES_PER_MB = 1024L * 1024L
        private const val SURVIVAL_AVAIL_MB = 380L
        private const val BALANCED_LATENCY_THRESHOLD_MS = 120.0
        private const val XNNPACK_CACHE_FILENAME = "xnnpack_weights.cache"
    }
}
