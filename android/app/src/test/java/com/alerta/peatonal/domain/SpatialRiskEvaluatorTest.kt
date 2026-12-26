package com.alerta.peatonal.domain

import com.alerta.peatonal.domain.model.Detection
import com.alerta.peatonal.domain.model.ModelContract
import com.alerta.peatonal.domain.model.RiskLevel
import com.alerta.peatonal.domain.model.Sector
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class SpatialRiskEvaluatorTest {

    private fun det(classId: Int, x1: Float, y1: Float, x2: Float, y2: Float, score: Float = 0.85f) =
        Detection(classId, score, x1, y1, x2, y2)

    @Test
    fun `single frame noise is filtered out and resets on safe frame`() {
        val evaluator = SpatialRiskEvaluator(ModelContract())
        // Peatón en WARN (altura 0.48 >= 0.42)
        val warnPool = arrayOf(det(3, 0.40f, 0.20f, 0.60f, 0.68f))

        // Frame 1: no debe sonar aún
        assertNull(evaluator.evaluate(warnPool, 1))

        // Frame 2: SAFE -> resetea contador
        assertNull(evaluator.evaluate(emptyArray(), 0))

        // Frame 3: vuelve a WARN -> sigue siendo frame 1 consecutivo, no debe sonar
        assertNull(evaluator.evaluate(warnPool, 1))

        // Frame 4: 2do frame consecutivo -> emite WARN
        val alert = evaluator.evaluate(warnPool, 1)
        assertNotNull(alert)
        assertEquals(RiskLevel.WARN, alert!!.level)
        assertEquals(Sector.CENTER, alert.sector)
        assertFalse(alert.isEmergencyBypass)
    }

    @Test
    fun `emergency bypass fires on single frame when metric is at least 1_25x danger`() {
        val evaluator = SpatialRiskEvaluator(ModelContract())
        // Peatón danger = 0.68; 1.25 * 0.68 = 0.85 -> altura 0.86 debe hacer bypass inmediato
        val pool = arrayOf(det(3, 0.35f, 0.05f, 0.65f, 0.91f))

        val alert = evaluator.evaluate(pool, 1)
        assertNotNull(alert)
        assertEquals(RiskLevel.DANGER, alert!!.level)
        assertTrue(alert.isEmergencyBypass)
    }

    @Test
    fun `aerial obstacle triggers only inside upper ROI and wins tie-breaker`() {
        val evaluator = SpatialRiskEvaluator(ModelContract())

        // Rama fuera del ROI superior (y1 = 0.60 > 0.55) -> ignorada
        val lowBranch = arrayOf(det(0, 0.40f, 0.60f, 0.65f, 0.85f))
        assertNull(evaluator.evaluate(lowBranch, 1))
        assertNull(evaluator.evaluate(lowBranch, 1))

        // Rama dentro del ROI superior (y1 = 0.15, cx = 0.50, maxDim = 0.20 >= 0.16 WARN)
        // + Poste simultáneo en WARN en CENTER -> debe ganar obstaculo_aereo por desempate
        val mixed = arrayOf(
            det(1, 0.45f, 0.30f, 0.55f, 0.75f), // poste h=0.45 (WARN)
            det(0, 0.40f, 0.15f, 0.60f, 0.33f)  // rama w=0.20 (WARN)
        )
        assertNull(evaluator.evaluate(mixed, 2))
        val alert = evaluator.evaluate(mixed, 2)
        assertNotNull(alert)
        assertEquals(0, alert!!.classId)
        assertEquals("obstaculo_aereo", alert.className)
    }

    @Test
    fun `distant vehicle below sqrt_area threshold does not false-alarm`() {
        val evaluator = SpatialRiskEvaluator(ModelContract())
        // Vehículo: w=0.35, h=0.35 -> sqrt(area)=0.35 < 0.38 warn
        val distantCar = arrayOf(det(2, 0.30f, 0.40f, 0.65f, 0.75f))

        assertNull(evaluator.evaluate(distantCar, 1))
        assertNull(evaluator.evaluate(distantCar, 1))
    }

    @Test
    fun `priority arbitrates danger over warn and assigns left center right sectors`() {
        val evaluator = SpatialRiskEvaluator(ModelContract())
        val pool = arrayOf(
            det(3, 0.40f, 0.20f, 0.60f, 0.65f), // peatón CENTER WARN (h=0.45)
            det(2, 0.02f, 0.15f, 0.62f, 0.75f)  // vehículo LEFT DANGER (sqrt(0.60*0.60)=0.60 >= 0.58)
        )

        assertNull(evaluator.evaluate(pool, 2))
        val alert = evaluator.evaluate(pool, 2)
        assertNotNull(alert)
        assertEquals(RiskLevel.DANGER, alert!!.level)
        assertEquals(2, alert.classId)
        assertEquals(Sector.LEFT, alert.sector)
    }

    @Test
    fun `fov factor falls back safely to 1_0 on invalid hardware values`() {
        assertEquals(1.0f, SpatialRiskEvaluator.computeFovFactor(null, 4.0f), 1e-4f)
        assertEquals(1.0f, SpatialRiskEvaluator.computeFovFactor(3.5f, null), 1e-4f)
        assertEquals(1.0f, SpatialRiskEvaluator.computeFovFactor(0f, 4.0f), 1e-4f)
    }
}
