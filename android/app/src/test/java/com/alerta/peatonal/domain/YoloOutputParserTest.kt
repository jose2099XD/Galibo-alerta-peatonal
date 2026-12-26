package com.alerta.peatonal.domain

import com.alerta.peatonal.domain.model.Detection
import com.alerta.peatonal.domain.model.ModelContract
import com.alerta.peatonal.domain.model.OutputLayout
import org.junit.Assert.assertEquals
import org.junit.Test

class YoloOutputParserTest {

    private fun createPool(size: Int = 20): Array<Detection> = Array(size) { Detection() }

    private fun writeAnchor(
        tensor: FloatArray,
        numAnchors: Int,
        anchorIdx: Int,
        cx: Float,
        cy: Float,
        w: Float,
        h: Float,
        classId: Int,
        score: Float
    ) {
        tensor[0 * numAnchors + anchorIdx] = cx
        tensor[1 * numAnchors + anchorIdx] = cy
        tensor[2 * numAnchors + anchorIdx] = w
        tensor[3 * numAnchors + anchorIdx] = h
        tensor[(4 + classId) * numAnchors + anchorIdx] = score
    }

    @Test
    fun `decodes channels-first normalized box and filters below threshold`() {
        val contract = ModelContract(
            inputSize = 320,
            outputLayout = OutputLayout.CHANNELS_FIRST_ANCHORS,
            outputShape = intArrayOf(1, 8, 2100),
            confThreshold = 0.35f,
            iouThreshold = 0.45f,
            maxDetections = 20
        )
        val parser = YoloOutputParser(contract)
        val raw = FloatArray(8 * 2100)

        // Ancla válida (clase 3 = peatón, score 0.82)
        writeAnchor(raw, 2100, 10, cx = 0.50f, cy = 0.50f, w = 0.20f, h = 0.40f, classId = 3, score = 0.82f)
        // Ancla por debajo del umbral (score 0.34)
        writeAnchor(raw, 2100, 25, cx = 0.20f, cy = 0.20f, w = 0.10f, h = 0.10f, classId = 1, score = 0.34f)

        val out = createPool()
        val count = parser.parse(raw, out)

        assertEquals(1, count)
        assertEquals(3, out[0].classId)
        assertEquals(0.82f, out[0].score, 1e-4f)
        assertEquals(0.40f, out[0].x1, 1e-4f)
        assertEquals(0.30f, out[0].y1, 1e-4f)
        assertEquals(0.60f, out[0].x2, 1e-4f)
        assertEquals(0.70f, out[0].y2, 1e-4f)
    }

    @Test
    fun `nms suppresses overlapping same-class boxes and keeps different-class boxes`() {
        val contract = ModelContract(
            outputShape = intArrayOf(1, 8, 2100),
            confThreshold = 0.35f,
            iouThreshold = 0.45f
        )
        val parser = YoloOutputParser(contract)
        val raw = FloatArray(8 * 2100)

        // Dos cajas casi idénticas de clase 2 (vehículo): debe sobrevivir la de score 0.90
        writeAnchor(raw, 2100, 5, cx = 0.50f, cy = 0.50f, w = 0.30f, h = 0.30f, classId = 2, score = 0.70f)
        writeAnchor(raw, 2100, 6, cx = 0.51f, cy = 0.50f, w = 0.30f, h = 0.30f, classId = 2, score = 0.90f)

        // Caja solapada de otra clase (clase 3 = peatón): NO debe suprimirse
        writeAnchor(raw, 2100, 7, cx = 0.50f, cy = 0.50f, w = 0.30f, h = 0.30f, classId = 3, score = 0.65f)

        val out = createPool()
        val count = parser.parse(raw, out)

        assertEquals(2, count)
        assertEquals(2, out[0].classId)
        assertEquals(0.90f, out[0].score, 1e-4f)
        assertEquals(3, out[1].classId)
        assertEquals(0.65f, out[1].score, 1e-4f)
    }

    @Test
    fun `clamps coordinates to unit interval and supports pixel-space coords`() {
        val contract = ModelContract(
            inputSize = 320,
            outputShape = intArrayOf(1, 8, 2100)
        )
        val parser = YoloOutputParser(contract)
        val raw = FloatArray(8 * 2100)

        // Borde izquierdo/superior fuera de [0,1]
        writeAnchor(raw, 2100, 0, cx = 0.05f, cy = 0.05f, w = 0.20f, h = 0.20f, classId = 0, score = 0.80f)
        // Coordenadas en píxeles [0..320]
        writeAnchor(raw, 2100, 1, cx = 160f, cy = 160f, w = 64f, h = 64f, classId = 1, score = 0.75f)

        val out = createPool()
        val count = parser.parse(raw, out)

        assertEquals(2, count)
        assertEquals(0.0f, out[0].x1, 1e-4f)
        assertEquals(0.0f, out[0].y1, 1e-4f)
        assertEquals(0.15f, out[0].x2, 1e-4f)
        assertEquals(0.15f, out[0].y2, 1e-4f)

        assertEquals(0.40f, out[1].x1, 1e-4f)
        assertEquals(0.40f, out[1].y1, 1e-4f)
        assertEquals(0.60f, out[1].x2, 1e-4f)
        assertEquals(0.60f, out[1].y2, 1e-4f)
    }

    @Test
    fun `respects maxDetections cap`() {
        val contract = ModelContract(
            outputShape = intArrayOf(1, 8, 2100),
            maxDetections = 3
        )
        val parser = YoloOutputParser(contract)
        val raw = FloatArray(8 * 2100)

        for (i in 0 until 6) {
            writeAnchor(
                raw,
                2100,
                i,
                cx = 0.1f + i * 0.15f,
                cy = 0.5f,
                w = 0.05f,
                h = 0.05f,
                classId = 1,
                score = 0.50f + i * 0.05f
            )
        }

        val out = createPool(size = 10)
        val count = parser.parse(raw, out)

        assertEquals(3, count)
        assertEquals(0.75f, out[0].score, 1e-4f)
    }

    @Test
    fun `decodes end-to-end xyxy score class layout`() {
        val contract = ModelContract(
            inputSize = 320,
            outputLayout = OutputLayout.E2E_XYXY_SCORE_CLASS,
            outputShape = intArrayOf(1, 300, 6),
            confThreshold = 0.35f,
            maxDetections = 20
        )
        val parser = YoloOutputParser(contract)
        val raw = FloatArray(300 * 6)

        // Fila 0: válida
        raw[0] = 0.10f; raw[1] = 0.20f; raw[2] = 0.40f; raw[3] = 0.80f; raw[4] = 0.88f; raw[5] = 0f
        // Fila 1: bajo umbral
        raw[6] = 0.20f; raw[7] = 0.20f; raw[8] = 0.30f; raw[9] = 0.30f; raw[10] = 0.20f; raw[11] = 2f

        val out = createPool()
        val count = parser.parse(raw, out)

        assertEquals(1, count)
        assertEquals(0, out[0].classId)
        assertEquals(0.88f, out[0].score, 1e-4f)
        assertEquals(0.10f, out[0].x1, 1e-4f)
        assertEquals(0.80f, out[0].y2, 1e-4f)
    }
}
