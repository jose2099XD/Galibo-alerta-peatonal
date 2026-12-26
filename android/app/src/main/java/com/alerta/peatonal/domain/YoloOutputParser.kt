package com.alerta.peatonal.domain

import com.alerta.peatonal.domain.model.Detection
import com.alerta.peatonal.domain.model.ModelContract
import com.alerta.peatonal.domain.model.OutputLayout
import kotlin.math.max
import kotlin.math.min

/**
 * Decodificador puro en Kotlin para salidas YOLO en LiteRT INT8/FP32.
 *
 * Diseñado con cero asignaciones en el hot-loop: reutiliza buffers internos fijos
 * y escribe el resultado directamente en el arreglo [outDetections] pre-alojado.
 */
class YoloOutputParser(
    private val contract: ModelContract
) {
    private val candClass = IntArray(MAX_CANDIDATES)
    private val candScore = FloatArray(MAX_CANDIDATES)
    private val candX1 = FloatArray(MAX_CANDIDATES)
    private val candY1 = FloatArray(MAX_CANDIDATES)
    private val candX2 = FloatArray(MAX_CANDIDATES)
    private val candY2 = FloatArray(MAX_CANDIDATES)
    private val order = IntArray(MAX_CANDIDATES)
    private val suppressed = BooleanArray(MAX_CANDIDATES)

    /**
     * Decodifica [output] y escribe hasta [outDetections].size detecciones válidas.
     *
     * @return Cantidad de detecciones escritas en [outDetections].
     */
    fun parse(output: FloatArray, outDetections: Array<Detection>): Int {
        if (output.isEmpty() || outDetections.isEmpty()) return 0

        return when (contract.outputLayout) {
            OutputLayout.CHANNELS_FIRST_ANCHORS -> parseChannelsFirst(output, outDetections)
            OutputLayout.E2E_XYXY_SCORE_CLASS -> parseEndToEnd(output, outDetections)
        }
    }

    private fun parseChannelsFirst(output: FloatArray, outDetections: Array<Detection>): Int {
        val shape = contract.outputShape
        val numAnchors = if (shape.size >= 3 && shape[2] > 0) shape[2] else DEFAULT_ANCHORS
        if (numAnchors <= 0 || output.size < 5 * numAnchors) return 0

        val totalChannels = output.size / numAnchors
        val numClasses = totalChannels - 4
        if (numClasses <= 0) return 0

        val confThreshold = contract.confThreshold
        val invInputSize = 1.0f / contract.inputSize.toFloat()

        var candCount = 0
        for (i in 0 until numAnchors) {
            var bestClass = -1
            var bestScore = confThreshold
            for (c in 0 until numClasses) {
                val score = output[(4 + c) * numAnchors + i]
                if (score >= bestScore) {
                    bestScore = score
                    bestClass = c
                }
            }
            if (bestClass < 0) continue

            var cx = output[i]
            var cy = output[numAnchors + i]
            var w = output[2 * numAnchors + i]
            var h = output[3 * numAnchors + i]

            // Normalizar si el modelo exportado emite coordenadas en píxeles [0..inputSize]
            if (cx > 1.5f || cy > 1.5f || w > 1.5f || h > 1.5f) {
                cx *= invInputSize
                cy *= invInputSize
                w *= invInputSize
                h *= invInputSize
            }

            val halfW = w * 0.5f
            val halfH = h * 0.5f
            val x1 = (cx - halfW).coerceIn(0f, 1f)
            val y1 = (cy - halfH).coerceIn(0f, 1f)
            val x2 = (cx + halfW).coerceIn(0f, 1f)
            val y2 = (cy + halfH).coerceIn(0f, 1f)
            if (x2 <= x1 || y2 <= y1) continue

            if (candCount < MAX_CANDIDATES) {
                candClass[candCount] = bestClass
                candScore[candCount] = bestScore
                candX1[candCount] = x1
                candY1[candCount] = y1
                candX2[candCount] = x2
                candY2[candCount] = y2
                order[candCount] = candCount
                suppressed[candCount] = false
                candCount++
            }
        }

        if (candCount == 0) return 0

        // Ordenar candidatos por score descendente sin asignaciones (insertion sort)
        for (i in 1 until candCount) {
            val keyIdx = order[i]
            val keyScore = candScore[keyIdx]
            var j = i - 1
            while (j >= 0 && candScore[order[j]] < keyScore) {
                order[j + 1] = order[j]
                j--
            }
            order[j + 1] = keyIdx
        }

        val limit = min(contract.maxDetections, outDetections.size)
        val iouThreshold = contract.iouThreshold
        var outCount = 0

        for (a in 0 until candCount) {
            val idxA = order[a]
            if (suppressed[idxA]) continue

            val clsA = candClass[idxA]
            outDetections[outCount].set(
                classId = clsA,
                score = candScore[idxA],
                x1 = candX1[idxA],
                y1 = candY1[idxA],
                x2 = candX2[idxA],
                y2 = candY2[idxA]
            )
            outCount++
            if (outCount >= limit) break

            for (b in (a + 1) until candCount) {
                val idxB = order[b]
                if (suppressed[idxB] || candClass[idxB] != clsA) continue
                if (computeIoU(idxA, idxB) >= iouThreshold) {
                    suppressed[idxB] = true
                }
            }
        }

        return outCount
    }

    private fun parseEndToEnd(output: FloatArray, outDetections: Array<Detection>): Int {
        val rowCount = output.size / 6
        val limit = min(contract.maxDetections, outDetections.size)
        val confThreshold = contract.confThreshold
        val invInputSize = 1.0f / contract.inputSize.toFloat()

        var outCount = 0
        for (i in 0 until rowCount) {
            val base = i * 6
            val score = output[base + 4]
            if (score < confThreshold) continue

            var x1 = output[base]
            var y1 = output[base + 1]
            var x2 = output[base + 2]
            var y2 = output[base + 3]

            if (x1 > 1.5f || y1 > 1.5f || x2 > 1.5f || y2 > 1.5f) {
                x1 *= invInputSize
                y1 *= invInputSize
                x2 *= invInputSize
                y2 *= invInputSize
            }

            x1 = x1.coerceIn(0f, 1f)
            y1 = y1.coerceIn(0f, 1f)
            x2 = x2.coerceIn(0f, 1f)
            y2 = y2.coerceIn(0f, 1f)
            if (x2 <= x1 || y2 <= y1) continue

            val classId = output[base + 5].toInt()
            outDetections[outCount].set(classId, score, x1, y1, x2, y2)
            outCount++
            if (outCount >= limit) break
        }
        return outCount
    }

    private fun computeIoU(a: Int, b: Int): Float {
        val interX1 = max(candX1[a], candX1[b])
        val interY1 = max(candY1[a], candY1[b])
        val interX2 = min(candX2[a], candX2[b])
        val interY2 = min(candY2[a], candY2[b])

        val interW = max(0f, interX2 - interX1)
        val interH = max(0f, interY2 - interY1)
        val interArea = interW * interH
        if (interArea <= 0f) return 0f

        val areaA = (candX2[a] - candX1[a]) * (candY2[a] - candY1[a])
        val areaB = (candX2[b] - candX1[b]) * (candY2[b] - candY1[b])
        val union = areaA + areaB - interArea
        return if (union > 0f) interArea / union else 0f
    }

    companion object {
        private const val MAX_CANDIDATES = 128
        private const val DEFAULT_ANCHORS = 2100
    }
}
