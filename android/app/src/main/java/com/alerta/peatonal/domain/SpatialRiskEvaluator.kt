package com.alerta.peatonal.domain

import com.alerta.peatonal.domain.model.ClassConfig
import com.alerta.peatonal.domain.model.Detection
import com.alerta.peatonal.domain.model.ModelContract
import com.alerta.peatonal.domain.model.RiskLevel
import com.alerta.peatonal.domain.model.RiskMetric
import com.alerta.peatonal.domain.model.Sector
import com.alerta.peatonal.domain.model.SpatialAlert
import kotlin.math.max
import kotlin.math.sqrt

/**
 * Evaluador de riesgo espacial proyectivo en Kotlin puro.
 *
 * - Calcula métricas específicas por clase normalizadas por [kFov].
 * - Sectoriza en LEFT (< 0.35), CENTER (0.35..0.65) y RIGHT (> 0.65).
 * - Arbitra 1 sola alerta máxima por frame:
 *   DANGER > WARN; desempate CENTER; desempate obstaculo_aereo; desempate métrica.
 * - Aplica filtro temporal de 2 frames consecutivos, con bypass inmediato en 1 frame
 *   si la métrica supera 1.25x el umbral danger.
 */
class SpatialRiskEvaluator(
    private val contract: ModelContract,
    initialKFov: Float = 1.0f
) {
    @Volatile
    var kFov: Float = initialKFov.coerceIn(MIN_KFOV, MAX_KFOV)
        private set

    private var consecutiveRiskFrames = 0

    fun updateFovFactor(newKFov: Float) {
        kFov = newKFov.coerceIn(MIN_KFOV, MAX_KFOV)
    }

    fun reset() {
        consecutiveRiskFrames = 0
    }

    fun evaluate(detections: Array<Detection>, count: Int): SpatialAlert? {
        if (count <= 0) {
            consecutiveRiskFrames = 0
            return null
        }

        val classes = contract.classes
        val fov = kFov

        var bestCfg: ClassConfig? = null
        var bestLevel = RiskLevel.SAFE
        var bestSector = Sector.CENTER
        var bestMetric = 0f
        var bestScore = 0f

        val limit = minOf(count, detections.size)
        for (i in 0 until limit) {
            val det = detections[i]
            val cfg = classes[det.classId] ?: continue

            val w = (det.x2 - det.x1).coerceAtLeast(0f)
            val h = (det.y2 - det.y1).coerceAtLeast(0f)
            if (w <= 0f || h <= 0f) continue

            val cx = (det.x1 + det.x2) * 0.5f

            val rawMetric = when (cfg.metric) {
                RiskMetric.MAX_DIM_UPPER_ROI -> {
                    if (det.y1 > UPPER_ROI_MAX_Y1 || cx < UPPER_ROI_MIN_CX || cx > UPPER_ROI_MAX_CX) {
                        continue
                    }
                    max(w, h)
                }
                RiskMetric.HEIGHT -> h
                RiskMetric.SQRT_AREA -> sqrt(w * h)
            }

            val metric = fov * rawMetric
            val level = when {
                metric >= cfg.dangerThreshold -> RiskLevel.DANGER
                metric >= cfg.warnThreshold -> RiskLevel.WARN
                else -> continue
            }

            val sector = when {
                cx < LEFT_SECTOR_MAX -> Sector.LEFT
                cx > RIGHT_SECTOR_MIN -> Sector.RIGHT
                else -> Sector.CENTER
            }

            if (isHigherPriority(level, sector, cfg, metric, bestLevel, bestSector, bestCfg, bestMetric)) {
                bestCfg = cfg
                bestLevel = level
                bestSector = sector
                bestMetric = metric
                bestScore = det.score
            }
        }

        val winner = bestCfg
        if (winner == null || bestLevel == RiskLevel.SAFE) {
            consecutiveRiskFrames = 0
            return null
        }

        consecutiveRiskFrames++
        val emergencyBypass =
            bestLevel == RiskLevel.DANGER && bestMetric >= winner.dangerThreshold * EMERGENCY_BYPASS_MULTIPLIER

        if (!emergencyBypass && consecutiveRiskFrames < REQUIRED_CONSECUTIVE_FRAMES) {
            return null
        }

        return SpatialAlert(
            classId = winner.classId,
            className = winner.name,
            level = bestLevel,
            sector = bestSector,
            normalizedMetric = bestMetric,
            score = bestScore,
            isEmergencyBypass = emergencyBypass
        )
    }

    private fun isHigherPriority(
        candLevel: RiskLevel,
        candSector: Sector,
        candCfg: ClassConfig,
        candMetric: Float,
        currLevel: RiskLevel,
        currSector: Sector,
        currCfg: ClassConfig?,
        currMetric: Float
    ): Boolean {
        if (currCfg == null) return true
        if (candLevel != currLevel) return candLevel.ordinal > currLevel.ordinal

        val candCenter = candSector == Sector.CENTER
        val currCenter = currSector == Sector.CENTER
        if (candCenter != currCenter) return candCenter

        val candAerial = candCfg.metric == RiskMetric.MAX_DIM_UPPER_ROI
        val currAerial = currCfg.metric == RiskMetric.MAX_DIM_UPPER_ROI
        if (candAerial != currAerial) return candAerial

        return candMetric > currMetric
    }

    companion object {
        private const val UPPER_ROI_MAX_Y1 = 0.55f
        private const val UPPER_ROI_MIN_CX = 0.20f
        private const val UPPER_ROI_MAX_CX = 0.80f

        private const val LEFT_SECTOR_MAX = 0.35f
        private const val RIGHT_SECTOR_MIN = 0.65f

        private const val REQUIRED_CONSECUTIVE_FRAMES = 2
        private const val EMERGENCY_BYPASS_MULTIPLIER = 1.25f

        private const val REF_SENSOR_FOCAL_RATIO = 1.0f
        private const val MIN_KFOV = 0.6f
        private const val MAX_KFOV = 1.6f

        /**
         * Calcula el factor de campo de visión k_fov desde CameraCharacteristics.
         * Devuelve 1.0f como fallback seguro si el HAL reporta valores nulos o inválidos.
         */
        fun computeFovFactor(focalLengthMm: Float?, sensorHeightMm: Float?): Float {
            if (focalLengthMm == null || sensorHeightMm == null) return 1.0f
            if (focalLengthMm <= 0f || sensorHeightMm <= 0f) return 1.0f
            val ratio = sensorHeightMm / focalLengthMm
            return (ratio / REF_SENSOR_FOCAL_RATIO).coerceIn(MIN_KFOV, MAX_KFOV)
        }
    }
}
