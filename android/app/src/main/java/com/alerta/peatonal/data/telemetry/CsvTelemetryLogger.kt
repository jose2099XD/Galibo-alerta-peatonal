package com.alerta.peatonal.data.telemetry

import android.content.Context
import android.os.Build
import android.os.SystemClock
import android.util.Log
import com.alerta.peatonal.domain.model.RiskLevel
import com.alerta.peatonal.domain.model.Sector
import com.alerta.peatonal.domain.model.SystemState
import com.alerta.peatonal.domain.model.ThermalStatusLevel
import java.io.Closeable
import java.io.File
import java.io.FileWriter
import java.util.concurrent.Executors

/**
 * Registrador experimental CSV (Sección 7.2):
 * - Buffer fijo en RAM con volcado asíncrono en hilo I/O cada 5 s (o inmediato ante onTrimMemory).
 * - Esquema: ts_ms,device,total_ram_mb,avail_ram_mb,pss_mb,ambient_c,state,threads,fps,
 *   infer_ms,e2e_ms,batt_c,thermal_status,batt_pct,top_cls,metric,sector,zone,alert
 */
class CsvTelemetryLogger(context: Context) : Closeable {

    private val telemetryDir: File = File(
        context.getExternalFilesDir(null) ?: context.filesDir,
        "telemetry"
    ).apply { mkdirs() }

    private val logFile: File = File(telemetryDir, "telemetry_session.csv")
    private val deviceName: String = (Build.MODEL ?: "unknown").replace(",", "_")

    private val buffer = ArrayList<String>(BUFFER_CAPACITY)
    private val lock = Any()
    private val ioExecutor = Executors.newSingleThreadExecutor { r ->
        Thread(r, "CsvTelemetryIO").apply { priority = Thread.MIN_PRIORITY }
    }
    private var lastFlushMs: Long = SystemClock.elapsedRealtime()

    init {
        if (!logFile.exists() || logFile.length() == 0L) {
            runCatching {
                FileWriter(logFile, true).use { it.write(CSV_HEADER) }
            }
        }
    }

    fun getLogFile(): File = logFile

    fun record(
        timestampMs: Long,
        totalRamMb: Long,
        availRamMb: Long,
        pssMb: Double,
        ambientC: Float,
        state: SystemState,
        threads: Int,
        fps: Double,
        inferMs: Double,
        e2eMs: Double,
        battC: Float,
        thermalStatus: ThermalStatusLevel,
        battPct: Int,
        topClass: String?,
        metric: Float,
        sector: Sector?,
        zone: RiskLevel?,
        alertEmitted: Boolean
    ) {
        val line = buildString(160) {
            append(timestampMs).append(',')
            append(deviceName).append(',')
            append(totalRamMb).append(',')
            append(availRamMb).append(',')
            append("%.1f".format(pssMb)).append(',')
            append("%.1f".format(ambientC)).append(',')
            append(state.name).append(',')
            append(threads).append(',')
            append("%.2f".format(fps)).append(',')
            append("%.2f".format(inferMs)).append(',')
            append("%.2f".format(e2eMs)).append(',')
            append("%.1f".format(battC)).append(',')
            append(thermalStatus.name).append(',')
            append(battPct).append(',')
            append(topClass ?: "-").append(',')
            append("%.4f".format(metric)).append(',')
            append(sector?.name ?: "-").append(',')
            append((zone ?: RiskLevel.SAFE).name).append(',')
            append(alertEmitted).append('\n')
        }

        var shouldFlush = false
        synchronized(lock) {
            buffer.add(line)
            val now = SystemClock.elapsedRealtime()
            if (buffer.size >= BUFFER_CAPACITY || (now - lastFlushMs) >= FLUSH_INTERVAL_MS) {
                shouldFlush = true
            }
        }
        if (shouldFlush) {
            flushAsync()
        }
    }

    fun flushAsync() {
        val toWrite = drainBuffer() ?: return
        ioExecutor.execute { writeRows(toWrite) }
    }

    fun flushBlocking() {
        val toWrite = drainBuffer() ?: return
        writeRows(toWrite)
    }

    private fun drainBuffer(): List<String>? {
        synchronized(lock) {
            if (buffer.isEmpty()) return null
            val copy = ArrayList(buffer)
            buffer.clear()
            lastFlushMs = SystemClock.elapsedRealtime()
            return copy
        }
    }

    private fun writeRows(rows: List<String>) {
        runCatching {
            FileWriter(logFile, true).use { writer ->
                for (row in rows) {
                    writer.write(row)
                }
            }
        }.onFailure { e ->
            Log.w(TAG, "Error escribiendo telemetría CSV: ${e.message}")
        }
    }

    override fun close() {
        flushBlocking()
        ioExecutor.shutdown()
    }

    companion object {
        private const val TAG = "CsvTelemetryLogger"
        private const val BUFFER_CAPACITY = 32
        private const val FLUSH_INTERVAL_MS = 5000L
        private const val CSV_HEADER =
            "ts_ms,device,total_ram_mb,avail_ram_mb,pss_mb,ambient_c,state,threads,fps," +
                "infer_ms,e2e_ms,batt_c,thermal_status,batt_pct,top_cls,metric,sector,zone,alert\n"
    }
}
