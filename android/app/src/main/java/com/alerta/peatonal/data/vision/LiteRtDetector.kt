package com.alerta.peatonal.data.vision

import android.content.Context
import android.os.SystemClock
import android.util.Log
import com.alerta.peatonal.domain.YoloOutputParser
import com.alerta.peatonal.domain.model.ClassConfig
import com.alerta.peatonal.domain.model.Detection
import com.alerta.peatonal.domain.model.ModelContract
import com.alerta.peatonal.domain.model.OutputLayout
import com.alerta.peatonal.domain.model.RiskMetric
import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.CompiledModel
import com.google.ai.edge.litert.TensorBuffer
import org.json.JSONObject
import java.io.Closeable
import java.io.File
import java.nio.ByteBuffer
import java.util.concurrent.Executors
import kotlin.math.min

/**
 * Resultado de una inferencia completa con tiempos desglosados y referencias al pool estático.
 */
class InferenceResult(
    var count: Int = 0,
    var preprocessMs: Double = 0.0,
    var inferMs: Double = 0.0,
    var parseMs: Double = 0.0,
    val detections: Array<Detection>
) {
    val totalMs: Double
        get() = preprocessMs + inferMs + parseMs
}

/**
 * Detector LiteRT CPU XNNPACK con política estricta de cero asignaciones por fotograma.
 *
 * Pre-aloja una única vez:
 * - [inputFloatArray] (320 * 320 * 3 floats)
 * - [normLut] (256 floats para evitar divisiones por píxel)
 * - [detectionPool] (arreglo fijo de [Detection] mutables)
 * - Buffers de entrada/salida de LiteRT reutilizados en cada frame
 */
class LiteRtDetector(
    private val context: Context,
    private val modelAssetPath: String,
    private val numThreads: Int
) : Closeable {

    val contract: ModelContract = loadContract()
    val resolvedContract: ModelContract

    private val inputSize = contract.inputSize
    private val inputFloatArray = FloatArray(inputSize * inputSize * 3)
    private val normLut = FloatArray(256) { it / 255.0f }

    private val detectionPool = Array(contract.maxDetections) { Detection() }
    private val reusableResult = InferenceResult(detections = detectionPool)

    private val compiledModel: CompiledModel
    private val inputBuffers: List<TensorBuffer>
    private val outputBuffers: List<TensorBuffer>
    private val parser: YoloOutputParser

    val inferenceExecutor = Executors.newSingleThreadExecutor { r ->
        Thread(r, "LiteRtInferenceThread").apply { priority = Thread.NORM_PRIORITY + 1 }
    }

    // Caché de mapeo de coordenadas para center-crop + nearest-neighbor sin asignaciones
    private var cachedWidth = -1
    private var cachedHeight = -1
    private var cachedRowStride = -1
    private var cachedPixelStride = -1
    private val srcXOffsets = IntArray(inputSize)
    private val srcYOffsets = IntArray(inputSize)

    @Volatile
    private var isClosed = false

    init {
        val cachePath = File(context.cacheDir, XNNPACK_CACHE_FILENAME).absolutePath
        val options = CompiledModel.Options(Accelerator.CPU).apply {
            cpuOptions = CompiledModel.CpuOptions(
                numThreads = numThreads,
                xnnPackWeightCachePath = cachePath
            )
        }
        compiledModel = CompiledModel.create(context.assets, modelAssetPath, options)
        inputBuffers = compiledModel.createInputBuffers()
        outputBuffers = compiledModel.createOutputBuffers()

        val resolvedContract = resolveActualOutputContract(contract)
        parser = YoloOutputParser(resolvedContract)
        this.resolvedContract = resolvedContract

        Log.i(
            TAG,
            "LiteRtDetector listo: model=$modelAssetPath, threads=$numThreads, " +
                "layout=${resolvedContract.outputLayout}, shape=${resolvedContract.outputShape.contentToString()}"
        )
    }

    /**
     * Ejecuta preprocesamiento + inferencia + decodificación NMS sobre un buffer RGBA_8888.
     * Debe invocarse únicamente desde [inferenceExecutor].
     */
    fun detectRgba(
        rgbaBuffer: ByteBuffer,
        width: Int,
        height: Int,
        rowStride: Int,
        pixelStride: Int
    ): InferenceResult {
        if (isClosed) {
            reusableResult.count = 0
            return reusableResult
        }

        val t0 = SystemClock.elapsedRealtimeNanos()
        preprocessRgba(rgbaBuffer, width, height, rowStride, pixelStride)
        val t1 = SystemClock.elapsedRealtimeNanos()

        inputBuffers[0].writeFloat(inputFloatArray)
        compiledModel.run(inputBuffers, outputBuffers)
        val rawOutput = outputBuffers[0].readFloat()
        val t2 = SystemClock.elapsedRealtimeNanos()

        val count = parser.parse(rawOutput, detectionPool)
        val t3 = SystemClock.elapsedRealtimeNanos()

        reusableResult.count = count
        reusableResult.preprocessMs = (t1 - t0) / 1_000_000.0
        reusableResult.inferMs = (t2 - t1) / 1_000_000.0
        reusableResult.parseMs = (t3 - t2) / 1_000_000.0
        return reusableResult
    }

    private fun preprocessRgba(
        rgbaBuffer: ByteBuffer,
        width: Int,
        height: Int,
        rowStride: Int,
        pixelStride: Int
    ) {
        if (width != cachedWidth ||
            height != cachedHeight ||
            rowStride != cachedRowStride ||
            pixelStride != cachedPixelStride
        ) {
            rebuildSamplingLut(width, height, rowStride, pixelStride)
        }

        var outIdx = 0
        val lut = normLut
        val xMap = srcXOffsets
        val yMap = srcYOffsets

        for (y in 0 until inputSize) {
            val rowBase = yMap[y]
            for (x in 0 until inputSize) {
                val idx = rowBase + xMap[x]
                val r = rgbaBuffer.get(idx).toInt() and 0xFF
                val g = rgbaBuffer.get(idx + 1).toInt() and 0xFF
                val b = rgbaBuffer.get(idx + 2).toInt() and 0xFF

                inputFloatArray[outIdx] = lut[r]
                inputFloatArray[outIdx + 1] = lut[g]
                inputFloatArray[outIdx + 2] = lut[b]
                outIdx += 3
            }
        }
    }

    private fun rebuildSamplingLut(
        width: Int,
        height: Int,
        rowStride: Int,
        pixelStride: Int
    ) {
        val cropSize = min(width, height)
        val offsetX = (width - cropSize) / 2
        val offsetY = (height - cropSize) / 2

        for (i in 0 until inputSize) {
            srcXOffsets[i] = (offsetX + (i * cropSize) / inputSize) * pixelStride
            srcYOffsets[i] = (offsetY + (i * cropSize) / inputSize) * rowStride
        }

        cachedWidth = width
        cachedHeight = height
        cachedRowStride = rowStride
        cachedPixelStride = pixelStride
    }

    private fun resolveActualOutputContract(base: ModelContract): ModelContract {
        val outSize = outputBuffers[0].readFloat().size
        return when {
            outSize % DEFAULT_ANCHORS == 0 && outSize >= 5 * DEFAULT_ANCHORS -> {
                val channels = outSize / DEFAULT_ANCHORS
                val resolvedClasses = if (channels == 84) cocoMockClasses() else base.classes
                base.copy(
                    outputLayout = OutputLayout.CHANNELS_FIRST_ANCHORS,
                    outputShape = intArrayOf(1, channels, DEFAULT_ANCHORS),
                    classes = resolvedClasses
                )
            }
            outSize % 6 == 0 && outSize > 0 -> {
                base.copy(
                    outputLayout = OutputLayout.E2E_XYXY_SCORE_CLASS,
                    outputShape = intArrayOf(1, outSize / 6, 6)
                )
            }
            else -> base
        }
    }

    private fun cocoMockClasses(): Map<Int, ClassConfig> = mapOf(
        0 to ClassConfig(0, "peaton", RiskMetric.HEIGHT, 0.42f, 0.68f),
        2 to ClassConfig(2, "vehiculo", RiskMetric.SQRT_AREA, 0.38f, 0.58f),
        5 to ClassConfig(5, "vehiculo", RiskMetric.SQRT_AREA, 0.38f, 0.58f),
        7 to ClassConfig(7, "vehiculo", RiskMetric.SQRT_AREA, 0.38f, 0.58f),
        9 to ClassConfig(9, "obstaculo_aereo", RiskMetric.MAX_DIM_UPPER_ROI, 0.16f, 0.28f),
        11 to ClassConfig(11, "obstaculo_aereo", RiskMetric.MAX_DIM_UPPER_ROI, 0.16f, 0.28f)
    )

    private fun loadContract(): ModelContract {
        return try {
            val raw = context.assets.open(CONTRACT_ASSET).bufferedReader().use { it.readText() }
            val json = JSONObject(raw)
            val layoutStr = json.optString("output_layout", OutputLayout.CHANNELS_FIRST_ANCHORS.name)
            val layout = runCatching { OutputLayout.valueOf(layoutStr) }
                .getOrDefault(OutputLayout.CHANNELS_FIRST_ANCHORS)

            val shapeArr = json.optJSONArray("output_shape")
            val shape = if (shapeArr != null && shapeArr.length() > 0) {
                IntArray(shapeArr.length()) { shapeArr.getInt(it) }
            } else {
                intArrayOf(1, 8, DEFAULT_ANCHORS)
            }

            ModelContract(
                version = json.optInt("version", 1),
                inputSize = json.optInt("input_size", 320),
                outputLayout = layout,
                outputShape = shape,
                confThreshold = json.optDouble("conf_threshold", 0.35).toFloat(),
                iouThreshold = json.optDouble("iou_threshold", 0.45).toFloat(),
                maxDetections = json.optInt("max_detections", 20)
            )
        } catch (e: Exception) {
            Log.w(TAG, "No se pudo leer $CONTRACT_ASSET, usando valores por defecto: ${e.message}")
            ModelContract()
        }
    }

    override fun close() {
        if (isClosed) return
        isClosed = true
        inferenceExecutor.shutdown()
        runCatching { inputBuffers.forEach { it.close() } }
        runCatching { outputBuffers.forEach { it.close() } }
        runCatching { compiledModel.close() }
    }

    companion object {
        private const val TAG = "LiteRtDetector"
        private const val CONTRACT_ASSET = "model_contract.json"
        private const val XNNPACK_CACHE_FILENAME = "xnnpack_weights.cache"
        private const val DEFAULT_ANCHORS = 2100
    }
}
