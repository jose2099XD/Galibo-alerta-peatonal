package com.alerta.peatonal.data.hardware

import android.app.ActivityManager
import android.content.BroadcastReceiver
import android.content.ComponentCallbacks2
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.content.res.Configuration
import android.os.BatteryManager
import android.os.PowerManager
import android.util.Log
import com.alerta.peatonal.domain.model.MemoryPressureLevel
import com.alerta.peatonal.domain.model.ThermalStatusLevel
import java.io.Closeable

/**
 * Monitor de salud del dispositivo de 4 GB RAM:
 * - PowerManager.OnThermalStatusChangedListener (API 29+)
 * - BatteryManager.EXTRA_TEMPERATURE
 * - ComponentCallbacks2.onTrimMemory + ActivityManager.MemoryInfo
 */
class DeviceHealthMonitor(
    context: Context,
    private val onThermalChanged: (ThermalStatusLevel, Float) -> Unit,
    private val onMemoryChanged: (MemoryPressureLevel, Long) -> Unit
) : Closeable {

    private val appContext = context.applicationContext
    private val powerManager = appContext.getSystemService(Context.POWER_SERVICE) as PowerManager
    private val activityManager = appContext.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager
    private val batteryManager = appContext.getSystemService(Context.BATTERY_SERVICE) as BatteryManager

    private var currentThermalStatus: ThermalStatusLevel = mapThermalStatus(powerManager.currentThermalStatus)
    private var currentBatteryTempC: Float = readStickyBatteryTempC()
    private var currentBatteryPct: Int = readBatteryPct()
    private var isRegistered = false

    private val thermalListener = PowerManager.OnThermalStatusChangedListener { status ->
        currentThermalStatus = mapThermalStatus(status)
        onThermalChanged(currentThermalStatus, currentBatteryTempC)
    }

    private val batteryReceiver = object : BroadcastReceiver() {
        override fun onReceive(ctx: Context?, intent: Intent?) {
            if (intent == null) return
            val tenths = intent.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, -1)
            val level = intent.getIntExtra(BatteryManager.EXTRA_LEVEL, -1)
            val scale = intent.getIntExtra(BatteryManager.EXTRA_SCALE, 100)
            if (level >= 0 && scale > 0) {
                currentBatteryPct = (level * 100) / scale
            }
            if (tenths > 0) {
                currentBatteryTempC = tenths / 10.0f
                onThermalChanged(currentThermalStatus, currentBatteryTempC)
            }
        }
    }

    private val componentCallbacks = object : ComponentCallbacks2 {
        override fun onTrimMemory(level: Int) {
            val pressure = when {
                level >= ComponentCallbacks2.TRIM_MEMORY_COMPLETE ||
                    level == ComponentCallbacks2.TRIM_MEMORY_RUNNING_CRITICAL -> MemoryPressureLevel.CRITICAL
                level >= ComponentCallbacks2.TRIM_MEMORY_RUNNING_LOW -> MemoryPressureLevel.RUNNING_LOW
                else -> MemoryPressureLevel.NORMAL
            }
            val availMb = readAvailMemMb()
            if (pressure != MemoryPressureLevel.NORMAL || availMb < LOW_AVAIL_MB) {
                Log.w(TAG, "onTrimMemory level=$level pressure=$pressure avail=${availMb}MB")
            }
            onMemoryChanged(pressure, availMb)
        }

        override fun onConfigurationChanged(newConfig: Configuration) = Unit

        @Deprecated("Deprecated in Java")
        override fun onLowMemory() {
            onMemoryChanged(MemoryPressureLevel.CRITICAL, readAvailMemMb())
        }
    }

    fun start() {
        if (isRegistered) return
        isRegistered = true
        powerManager.addThermalStatusListener(thermalListener)
        appContext.registerReceiver(batteryReceiver, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        appContext.registerComponentCallbacks(componentCallbacks)

        // Emitir lectura inicial
        onThermalChanged(currentThermalStatus, currentBatteryTempC)
        onMemoryChanged(MemoryPressureLevel.NORMAL, readAvailMemMb())
    }

    fun readAvailMemMb(): Long {
        val info = ActivityManager.MemoryInfo()
        activityManager.getMemoryInfo(info)
        return info.availMem / BYTES_PER_MB
    }

    fun readTotalMemMb(): Long {
        val info = ActivityManager.MemoryInfo()
        activityManager.getMemoryInfo(info)
        return info.totalMem / BYTES_PER_MB
    }

    fun currentTemperatureC(): Float = currentBatteryTempC

    fun currentThermalLevel(): ThermalStatusLevel = currentThermalStatus

    fun currentBatteryPercent(): Int = currentBatteryPct

    private fun readBatteryPct(): Int {
        val pct = batteryManager.getIntProperty(BatteryManager.BATTERY_PROPERTY_CAPACITY)
        return if (pct in 0..100) pct else -1
    }

    private fun readStickyBatteryTempC(): Float {
        val sticky = appContext.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        val tenths = sticky?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, 300) ?: 300
        return tenths / 10.0f
    }

    override fun close() {
        if (!isRegistered) return
        isRegistered = false
        runCatching { powerManager.removeThermalStatusListener(thermalListener) }
        runCatching { appContext.unregisterReceiver(batteryReceiver) }
        runCatching { appContext.unregisterComponentCallbacks(componentCallbacks) }
    }

    companion object {
        private const val TAG = "DeviceHealthMonitor"
        private const val BYTES_PER_MB = 1024L * 1024L
        private const val LOW_AVAIL_MB = 380L

        private fun mapThermalStatus(status: Int): ThermalStatusLevel = when (status) {
            PowerManager.THERMAL_STATUS_NONE -> ThermalStatusLevel.NONE
            PowerManager.THERMAL_STATUS_LIGHT -> ThermalStatusLevel.LIGHT
            PowerManager.THERMAL_STATUS_MODERATE -> ThermalStatusLevel.MODERATE
            PowerManager.THERMAL_STATUS_SEVERE -> ThermalStatusLevel.SEVERE
            PowerManager.THERMAL_STATUS_CRITICAL,
            PowerManager.THERMAL_STATUS_EMERGENCY,
            PowerManager.THERMAL_STATUS_SHUTDOWN -> ThermalStatusLevel.CRITICAL
            else -> ThermalStatusLevel.NONE
        }
    }
}
