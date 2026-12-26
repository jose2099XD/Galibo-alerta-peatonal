package com.alerta.peatonal.domain

import com.alerta.peatonal.domain.model.DeviceProfileResult
import com.alerta.peatonal.domain.model.MemoryPressureLevel
import com.alerta.peatonal.domain.model.PerformanceProfile
import com.alerta.peatonal.domain.model.SystemState
import com.alerta.peatonal.domain.model.ThermalStatusLevel

/**
 * Decisión determinista emitida por [AdaptiveGovernor] ante eventos de ciclo de vida,
 * temperatura o presión de memoria.
 */
data class GovernorDecision(
    val state: SystemState,
    val profile: PerformanceProfile,
    val shouldFlushTelemetry: Boolean = false,
    val thermalCriticalPaused: Boolean = false
)

/**
 * Gobernador adaptativo en Kotlin puro (Sección 3.2 y 4).
 *
 * Controla la máquina de estados finitos y ajusta la cadencia de inferencia
 * sin re-instanciar el modelo en RAM:
 * - Degrada a ACTIVE_SURVIVAL (350 ms) ante temp >= 40.0 °C, THERMAL_STATUS_MODERATE,
 *   TRIM_MEMORY_RUNNING_LOW o availMem < 380 MB.
 * - Pausa por seguridad ante THERMAL_STATUS_CRITICAL (>= 45 °C) hasta bajar a <= 41 °C.
 * - Recupera de supervivencia a ACTIVE_CONSERVATIVE con histéresis (<= 38.5 °C y RAM estable).
 */
class AdaptiveGovernor {

    var state: SystemState = SystemState.IDLE
        private set

    var currentProfile: PerformanceProfile = PerformanceProfile.ACTIVE_CONSERVATIVE
        private set

    private var baseActiveState: SystemState = SystemState.ACTIVE_CONSERVATIVE
    private var baseProfile: PerformanceProfile = PerformanceProfile.ACTIVE_CONSERVATIVE

    private var lastThermalStatus: ThermalStatusLevel = ThermalStatusLevel.NONE
    private var lastBatteryTempC: Float = 30.0f
    private var lastMemoryPressure: MemoryPressureLevel = MemoryPressureLevel.NORMAL
    private var lastAvailMemMb: Long = Long.MAX_VALUE
    private var isLensBlocked: Boolean = false
    private var isUserPaused: Boolean = false
    private var isThermalCriticalPaused: Boolean = false

    fun onStart(): GovernorDecision {
        isUserPaused = false
        isThermalCriticalPaused = false
        isLensBlocked = false
        state = SystemState.WARMING_UP
        return snapshot()
    }

    fun onWarmupComplete(profileResult: DeviceProfileResult): GovernorDecision {
        baseProfile = profileResult.selectedProfile
        baseActiveState = when (profileResult.selectedProfile) {
            PerformanceProfile.ACTIVE_BALANCED -> SystemState.ACTIVE_BALANCED
            PerformanceProfile.ACTIVE_CONSERVATIVE -> SystemState.ACTIVE_CONSERVATIVE
            PerformanceProfile.ACTIVE_SURVIVAL -> SystemState.ACTIVE_SURVIVAL
        }
        lastAvailMemMb = profileResult.availMemMb
        if (profileResult.isLowMemory) {
            lastMemoryPressure = MemoryPressureLevel.RUNNING_LOW
        }
        return recomputeState(shouldFlush = false)
    }

    fun onThermalUpdate(status: ThermalStatusLevel, batteryTempC: Float): GovernorDecision {
        lastThermalStatus = status
        lastBatteryTempC = batteryTempC
        return recomputeState(shouldFlush = false)
    }

    fun onMemoryUpdate(pressure: MemoryPressureLevel, availMemMb: Long): GovernorDecision {
        lastMemoryPressure = pressure
        lastAvailMemMb = availMemMb
        val flush = pressure >= MemoryPressureLevel.RUNNING_LOW || availMemMb < LOW_AVAIL_MEM_MB
        return recomputeState(shouldFlush = flush)
    }

    fun onLensBlockedChanged(blocked: Boolean): GovernorDecision {
        isLensBlocked = blocked
        return recomputeState(shouldFlush = false)
    }

    fun onPauseRequested(): GovernorDecision {
        isUserPaused = true
        return recomputeState(shouldFlush = false)
    }

    fun onResumeRequested(): GovernorDecision {
        isUserPaused = false
        return recomputeState(shouldFlush = false)
    }

    fun onStopRequested(): GovernorDecision {
        state = SystemState.IDLE
        isUserPaused = false
        isLensBlocked = false
        isThermalCriticalPaused = false
        return snapshot()
    }

    private fun recomputeState(shouldFlush: Boolean): GovernorDecision {
        if (state == SystemState.IDLE) return snapshot(shouldFlush)

        // 1. Pausa explícita del usuario o por pérdida de cámara
        if (isUserPaused) {
            state = SystemState.PAUSED
            return snapshot(shouldFlush)
        }

        // 2. Protección térmica crítica (>= 45 °C o THERMAL_STATUS_CRITICAL) con histéresis hasta <= 41 °C
        if (lastThermalStatus == ThermalStatusLevel.CRITICAL || lastBatteryTempC >= CRITICAL_TEMP_C) {
            isThermalCriticalPaused = true
        } else if (isThermalCriticalPaused &&
            lastThermalStatus < ThermalStatusLevel.CRITICAL &&
            lastBatteryTempC <= CRITICAL_RECOVER_TEMP_C
        ) {
            isThermalCriticalPaused = false
        }

        if (isThermalCriticalPaused) {
            state = SystemState.PAUSED
            return snapshot(shouldFlush)
        }

        // 3. Lente cubierto
        if (isLensBlocked) {
            state = SystemState.LENS_BLOCKED
            return snapshot(shouldFlush)
        }

        // 4. Evaluación de supervivencia por temperatura o presión de RAM
        val thermalNeedsSurvival =
            lastThermalStatus >= ThermalStatusLevel.MODERATE || lastBatteryTempC >= SURVIVAL_TEMP_C
        val memoryNeedsSurvival =
            lastMemoryPressure >= MemoryPressureLevel.RUNNING_LOW || lastAvailMemMb < LOW_AVAIL_MEM_MB

        if (thermalNeedsSurvival || memoryNeedsSurvival) {
            state = SystemState.ACTIVE_SURVIVAL
            currentProfile = PerformanceProfile.ACTIVE_SURVIVAL
            return snapshot(shouldFlush)
        }

        // 5. Histéresis de recuperación desde ACTIVE_SURVIVAL -> ACTIVE_CONSERVATIVE
        if (state == SystemState.ACTIVE_SURVIVAL) {
            val thermalRecovered =
                lastThermalStatus <= ThermalStatusLevel.LIGHT && lastBatteryTempC <= SURVIVAL_RECOVER_TEMP_C
            val memoryRecovered =
                lastMemoryPressure == MemoryPressureLevel.NORMAL && lastAvailMemMb >= LOW_AVAIL_MEM_MB
            if (thermalRecovered && memoryRecovered) {
                state = SystemState.ACTIVE_CONSERVATIVE
                currentProfile = PerformanceProfile.ACTIVE_CONSERVATIVE
            }
            return snapshot(shouldFlush)
        }

        // 6. Estado activo normal (BALANCED o CONSERVATIVE)
        if (state == SystemState.WARMING_UP || state == SystemState.PAUSED || state == SystemState.LENS_BLOCKED) {
            state = if (state == SystemState.PAUSED || state == SystemState.LENS_BLOCKED) {
                SystemState.ACTIVE_CONSERVATIVE
            } else {
                baseActiveState
            }
            currentProfile = if (state == SystemState.ACTIVE_BALANCED) {
                PerformanceProfile.ACTIVE_BALANCED
            } else {
                PerformanceProfile.ACTIVE_CONSERVATIVE
            }
        }

        return snapshot(shouldFlush)
    }

    private fun snapshot(shouldFlush: Boolean = false) = GovernorDecision(
        state = state,
        profile = currentProfile,
        shouldFlushTelemetry = shouldFlush,
        thermalCriticalPaused = isThermalCriticalPaused
    )

    companion object {
        const val SURVIVAL_TEMP_C = 40.0f
        const val SURVIVAL_RECOVER_TEMP_C = 38.5f
        const val CRITICAL_TEMP_C = 45.0f
        const val CRITICAL_RECOVER_TEMP_C = 41.0f
        const val LOW_AVAIL_MEM_MB = 380L
    }
}
