package com.alerta.peatonal.domain

import com.alerta.peatonal.domain.model.DeviceProfileResult
import com.alerta.peatonal.domain.model.MemoryPressureLevel
import com.alerta.peatonal.domain.model.PerformanceProfile
import com.alerta.peatonal.domain.model.SystemState
import com.alerta.peatonal.domain.model.ThermalStatusLevel
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class AdaptiveGovernorTest {

    private fun balancedProfile(availMb: Long = 800L) = DeviceProfileResult(
        totalMemMb = 3700L,
        availMemMb = availMb,
        lowMemThresholdMb = 350L,
        isLowMemory = false,
        selectedProfile = PerformanceProfile.ACTIVE_BALANCED,
        optimalThreads = 4,
        latency2ThreadsMs = 130.0,
        latency4ThreadsMs = 95.0
    )

    @Test
    fun `degrades to survival at 40C and recovers with hysteresis only at or below 38_5C`() {
        val gov = AdaptiveGovernor()
        gov.onStart()
        val start = gov.onWarmupComplete(balancedProfile())
        assertEquals(SystemState.ACTIVE_BALANCED, start.state)
        assertEquals(180L, start.profile.intervalMs)

        // Sube a 40.0 °C -> ACTIVE_SURVIVAL (350 ms)
        val hot = gov.onThermalUpdate(ThermalStatusLevel.NONE, 40.0f)
        assertEquals(SystemState.ACTIVE_SURVIVAL, hot.state)
        assertEquals(350L, hot.profile.intervalMs)

        // Baja a 39.0 °C -> histéresis mantiene ACTIVE_SURVIVAL
        val stillWarm = gov.onThermalUpdate(ThermalStatusLevel.LIGHT, 39.0f)
        assertEquals(SystemState.ACTIVE_SURVIVAL, stillWarm.state)

        // Baja a 38.5 °C -> recupera a ACTIVE_CONSERVATIVE (260 ms)
        val recovered = gov.onThermalUpdate(ThermalStatusLevel.LIGHT, 38.5f)
        assertEquals(SystemState.ACTIVE_CONSERVATIVE, recovered.state)
        assertEquals(260L, recovered.profile.intervalMs)
    }

    @Test
    fun `critical thermal status pauses system until cooled below 41C`() {
        val gov = AdaptiveGovernor()
        gov.onStart()
        gov.onWarmupComplete(balancedProfile())

        val critical = gov.onThermalUpdate(ThermalStatusLevel.CRITICAL, 45.2f)
        assertEquals(SystemState.PAUSED, critical.state)
        assertTrue(critical.thermalCriticalPaused)

        // A 42.0 °C todavía sigue pausado por histéresis
        val cooling = gov.onThermalUpdate(ThermalStatusLevel.SEVERE, 42.0f)
        assertEquals(SystemState.PAUSED, cooling.state)
        assertTrue(cooling.thermalCriticalPaused)

        // A 41.0 °C libera la pausa crítica (entra a SURVIVAL por >= 40C)
        val resumed = gov.onThermalUpdate(ThermalStatusLevel.MODERATE, 41.0f)
        assertFalse(resumed.thermalCriticalPaused)
        assertEquals(SystemState.ACTIVE_SURVIVAL, resumed.state)
    }

    @Test
    fun `low memory triggers survival and telemetry flush`() {
        val gov = AdaptiveGovernor()
        gov.onStart()
        gov.onWarmupComplete(balancedProfile())

        val lowRam = gov.onMemoryUpdate(MemoryPressureLevel.RUNNING_LOW, 360L)
        assertEquals(SystemState.ACTIVE_SURVIVAL, lowRam.state)
        assertTrue(lowRam.shouldFlushTelemetry)

        val restored = gov.onMemoryUpdate(MemoryPressureLevel.NORMAL, 650L)
        assertEquals(SystemState.ACTIVE_CONSERVATIVE, restored.state)
    }

    @Test
    fun `lens blocked and user pause transitions`() {
        val gov = AdaptiveGovernor()
        gov.onStart()
        gov.onWarmupComplete(balancedProfile())

        assertEquals(SystemState.LENS_BLOCKED, gov.onLensBlockedChanged(true).state)
        assertEquals(SystemState.ACTIVE_CONSERVATIVE, gov.onLensBlockedChanged(false).state)
        assertEquals(SystemState.PAUSED, gov.onPauseRequested().state)
        assertEquals(SystemState.ACTIVE_CONSERVATIVE, gov.onResumeRequested().state)
        assertEquals(SystemState.IDLE, gov.onStopRequested().state)
    }
}
