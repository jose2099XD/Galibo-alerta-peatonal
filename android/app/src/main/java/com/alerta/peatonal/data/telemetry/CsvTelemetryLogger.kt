package com.alerta.peatonal.data.telemetry

import android.content.Context
import android.os.SystemClock
import android.util.Log
import com.alerta.peatonal.domain.model.RiskLevel
import com.alerta.peatonal.domain.model.Sector
import com.alerta.peatonal.domain.model.SystemState
import java.io.Closeable
import java.io.File
import java.io.FileWriter

/**
 * Logger CSV con buffer fijo en RAM y volcado a disco cada 5 s (o inmediato ante onTrimMemory).
 */
class CsvTelemetryLogger(context: Context) : Closeable {

    private val logFile: File = File(
        context.getExternalFilesDir(null) ?: context.filesDir,
        "telemetry_session.csv"
    )
    private val buffer = ArrayList<String>(BUFFER_CAPACITY)
    private val lock = Any()
    private var lastFlushMs: Long = SystemClock.elapsedRealtime()

    init {
        if (!logFile.exists() || logFile.length() == 0L) {
            runCatching {
                FileWriter(logFile, true).use {
                    it.write("ts_ms,state,e2e_ms,pss_mb,avail_mb,temp_c,alert_level,alert_class,sector\n")
                }
            }
        }
    }

    fun record(
        timestampMs: Long,
        state: SystemState,
        e2eMs: Double,
        pssMb: Double,
        availMb: Long,
        tempC: Float,
        alertLevel: RiskLevel?,
        alertClass: String?,
        sector: Sector?
    ) {
        val line = "$timestampMs,$state,${"%.1f".format(e2eMs)},${"%.1f".format(pssMb)}," +
            "$availMb,${"%.1f".format(tempC)},${alertLevel ?: "NONE"},${alertClass ?: "-"},${sector ?: "-"}\n"

        var shouldFlush = false
        synchronized(lock) {
            buffer.add(line)
            val now = SystemClock.elapsedRealtime()
            if (buffer.size >= BUFFER_CAPACITY || (now - lastFlushMs) >= FLUSH_INTERVAL_MS) {
                shouldFlush = true
            }
        }
        if (shouldFlush) {
            flush()
        }
    }

    fun flush() {
        val toWrite: List<String>
        synchronized(lock) {
            if (buffer.isEmpty()) return
            toWrite = ArrayList(buffer)
            buffer.clear()
            lastFlushMs = SystemClock.elapsedRealtime()
        }

        runCatching {
            FileWriter(logFile, true).use { writer ->
                for (row in toWrite) {
                    writer.write(row)
                }
            }
        }.onFailure { e ->
            Log.w(TAG, "Error escribiendo telemetría CSV: ${e.message}")
        }
    }

    override fun close() {
        flush()
    }

    companion object {
        private const val TAG = "CsvTelemetryLogger"
        private const val BUFFER_CAPACITY = 32
        private const val FLUSH_INTERVAL_MS = 5000L
    }
}
