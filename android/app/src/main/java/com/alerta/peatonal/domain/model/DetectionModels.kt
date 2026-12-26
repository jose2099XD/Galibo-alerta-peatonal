package com.alerta.peatonal.domain.model

/**
 * Layout del tensor de salida del modelo YOLO exportado a LiteRT.
 */
enum class OutputLayout {
    /** Tensor crudo [1, 4 + numClasses, numAnchors] que requiere NMS en Kotlin. */
    CHANNELS_FIRST_ANCHORS,

    /** Tensor post-NMS embebido [1, maxDetections, 6] con [x1, y1, x2, y2, score, classId]. */
    E2E_XYXY_SCORE_CLASS
}

/**
 * Métrica proyectiva específica por clase de obstáculo.
 */
enum class RiskMetric {
    /** max(w, h) restringido al ROI superior (y1 <= 0.55, cx en 0.20..0.80). */
    MAX_DIM_UPPER_ROI,

    /** Altura normalizada (postes, columnas, peatones). */
    HEIGHT,

    /** Raíz cuadrada del área (vehículos). */
    SQRT_AREA
}

data class ClassConfig(
    val classId: Int,
    val name: String,
    val metric: RiskMetric,
    val warnThreshold: Float,
    val dangerThreshold: Float
)

enum class Sector {
    LEFT,
    CENTER,
    RIGHT
}

enum class RiskLevel {
    SAFE,
    WARN,
    DANGER
}

data class SpatialAlert(
    val classId: Int,
    val className: String,
    val level: RiskLevel,
    val sector: Sector,
    val normalizedMetric: Float,
    val score: Float,
    val isEmergencyBypass: Boolean = false
)

/**
 * Estados operativos de la máquina de estados finitos (Sección 3.2).
 */
enum class SystemState {
    IDLE,
    WARMING_UP,
    ACTIVE_BALANCED,
    ACTIVE_CONSERVATIVE,
    ACTIVE_SURVIVAL,
    LENS_BLOCKED,
    PAUSED
}

enum class ThermalStatusLevel {
    NONE,
    LIGHT,
    MODERATE,
    SEVERE,
    CRITICAL
}

enum class MemoryPressureLevel {
    NORMAL,
    RUNNING_LOW,
    CRITICAL
}

/**
 * Perfil de rendimiento adaptado al hardware real de 4 GB RAM.
 */
enum class PerformanceProfile(
    val intervalMs: Long,
    val defaultThreads: Int
) {
    /** SoC big.LITTLE (ej. Unisoc T606, Helio G85, Snapdragon 680). */
    ACTIVE_BALANCED(intervalMs = 180L, defaultThreads = 4),

    /** SoC 8xA53 in-order o 32-bit (ej. Helio G36/G37). */
    ACTIVE_CONSERVATIVE(intervalMs = 260L, defaultThreads = 2),

    /** Degradación por temperatura >= 40 °C o presión de RAM (< 380 MB / TRIM_MEMORY_LOW). */
    ACTIVE_SURVIVAL(intervalMs = 350L, defaultThreads = 2)
}

/**
 * Contrato único de verdad entre el export de Colab y la app Android.
 */
data class ModelContract(
    val version: Int = 1,
    val inputSize: Int = 320,
    val outputLayout: OutputLayout = OutputLayout.CHANNELS_FIRST_ANCHORS,
    val outputShape: IntArray = intArrayOf(1, 8, 2100),
    val confThreshold: Float = 0.35f,
    val iouThreshold: Float = 0.45f,
    val maxDetections: Int = 20,
    val classes: Map<Int, ClassConfig> = defaultClasses()
) {
    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is ModelContract) return false
        return version == other.version &&
            inputSize == other.inputSize &&
            outputLayout == other.outputLayout &&
            outputShape.contentEquals(other.outputShape) &&
            confThreshold == other.confThreshold &&
            iouThreshold == other.iouThreshold &&
            maxDetections == other.maxDetections &&
            classes == other.classes
    }

    override fun hashCode(): Int {
        var result = version
        result = 31 * result + inputSize
        result = 31 * result + outputLayout.hashCode()
        result = 31 * result + outputShape.contentHashCode()
        result = 31 * result + confThreshold.hashCode()
        result = 31 * result + iouThreshold.hashCode()
        result = 31 * result + maxDetections
        result = 31 * result + classes.hashCode()
        return result
    }

    companion object {
        fun defaultClasses(): Map<Int, ClassConfig> = mapOf(
            0 to ClassConfig(0, "obstaculo_aereo", RiskMetric.MAX_DIM_UPPER_ROI, 0.16f, 0.28f),
            1 to ClassConfig(1, "poste_columna", RiskMetric.HEIGHT, 0.42f, 0.68f),
            2 to ClassConfig(2, "vehiculo", RiskMetric.SQRT_AREA, 0.38f, 0.58f),
            3 to ClassConfig(3, "peaton", RiskMetric.HEIGHT, 0.42f, 0.68f)
        )
    }
}

/**
 * Detección mutable pre-alojada para evitar asignaciones en el hot-loop.
 * Todas las coordenadas están normalizadas en [0.0, 1.0].
 */
class Detection(
    var classId: Int = -1,
    var score: Float = 0f,
    var x1: Float = 0f,
    var y1: Float = 0f,
    var x2: Float = 0f,
    var y2: Float = 0f
) {
    fun set(classId: Int, score: Float, x1: Float, y1: Float, x2: Float, y2: Float) {
        this.classId = classId
        this.score = score
        this.x1 = x1
        this.y1 = y1
        this.x2 = x2
        this.y2 = y2
    }

    fun reset() {
        classId = -1
        score = 0f
        x1 = 0f
        y1 = 0f
        x2 = 0f
        y2 = 0f
    }
}

/**
 * Resultado del perfilado de dispositivo en el arranque (Fase 1).
 */
data class DeviceProfileResult(
    val totalMemMb: Long,
    val availMemMb: Long,
    val lowMemThresholdMb: Long,
    val isLowMemory: Boolean,
    val selectedProfile: PerformanceProfile,
    val optimalThreads: Int,
    val latency2ThreadsMs: Double,
    val latency4ThreadsMs: Double
)
