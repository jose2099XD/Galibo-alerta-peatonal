package com.alerta.peatonal.data.feedback

import android.content.Context
import android.media.AudioAttributes
import android.media.AudioFocusRequest
import android.media.AudioManager
import android.media.SoundPool
import android.os.Build
import android.os.SystemClock
import android.os.VibrationEffect
import android.os.Vibrator
import android.os.VibratorManager
import com.alerta.peatonal.R
import com.alerta.peatonal.domain.model.RiskLevel
import com.alerta.peatonal.domain.model.Sector
import com.alerta.peatonal.domain.model.SpatialAlert
import java.io.Closeable

/**
 * Despachador sensorial (SoundPool estéreo + AudioFocus + VibratorCompat).
 *
 * - Paneo estéreo por sector: LEFT (1.0, 0.25), CENTER (1.0, 1.0), RIGHT (0.25, 1.0).
 * - Cooldown de 2000 ms, con interrupción inmediata si escala WARN -> DANGER.
 * - Ante AUDIOFOCUS_LOSS_TRANSIENT (llamada entrante), silencia alertas WARN
 *   pero mantiene vibración háptica de emergencia ante DANGER.
 */
class SensoryDispatcher(context: Context) : Closeable {

    private val appContext = context.applicationContext
    private val audioManager = appContext.getSystemService(Context.AUDIO_SERVICE) as AudioManager
    private val vibrator: Vibrator? = resolveVibrator(appContext)

    private val soundPool: SoundPool = SoundPool.Builder()
        .setMaxStreams(MAX_STREAMS)
        .setAudioAttributes(
            AudioAttributes.Builder()
                .setUsage(AudioAttributes.USAGE_ASSISTANCE_ACCESSIBILITY)
                .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                .build()
        )
        .build()

    private val soundObstaculoFrente = soundPool.load(appContext, R.raw.obstaculo_frente, 1)
    private val soundMuyCerca = soundPool.load(appContext, R.raw.muy_cerca, 1)
    private val soundCuidadoArriba = soundPool.load(appContext, R.raw.cuidado_arriba, 1)
    private val soundCamaraCubierta = soundPool.load(appContext, R.raw.camara_cubierta, 1)
    private val soundModoActivo = soundPool.load(appContext, R.raw.modo_activo, 1)
    private val soundModoPausa = soundPool.load(appContext, R.raw.modo_pausa, 1)

    @Volatile
    var isSilentHapticMode: Boolean = false

    @Volatile
    private var hasAudioFocusTransientLoss: Boolean = false

    private var lastAlertTimeMs: Long = 0L
    private var lastAlertLevel: RiskLevel = RiskLevel.SAFE
    private var lastStreamId: Int = 0
    private var lastLensBlockedAudioMs: Long = 0L

    private val focusListener = AudioManager.OnAudioFocusChangeListener { change ->
        hasAudioFocusTransientLoss = when (change) {
            AudioManager.AUDIOFOCUS_LOSS,
            AudioManager.AUDIOFOCUS_LOSS_TRANSIENT,
            AudioManager.AUDIOFOCUS_LOSS_TRANSIENT_CAN_DUCK -> true
            AudioManager.AUDIOFOCUS_GAIN -> false
            else -> hasAudioFocusTransientLoss
        }
    }

    private val focusRequest: AudioFocusRequest =
        AudioFocusRequest.Builder(AudioManager.AUDIOFOCUS_GAIN_TRANSIENT_MAY_DUCK)
            .setAudioAttributes(
                AudioAttributes.Builder()
                    .setUsage(AudioAttributes.USAGE_ASSISTANCE_ACCESSIBILITY)
                    .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                    .build()
            )
            .setOnAudioFocusChangeListener(focusListener)
            .build()

    init {
        audioManager.requestAudioFocus(focusRequest)
    }

    fun dispatchAlert(alert: SpatialAlert) {
        val now = SystemClock.elapsedRealtime()
        val isEscalation = alert.level == RiskLevel.DANGER && lastAlertLevel == RiskLevel.WARN

        if (!isEscalation && !alert.isEmergencyBypass && (now - lastAlertTimeMs) < ALERT_COOLDOWN_MS) {
            return
        }

        lastAlertTimeMs = now
        lastAlertLevel = alert.level

        // Háptica: siempre activa en DANGER (incluso durante llamada entrante o modo silencio)
        triggerHapticForAlert(alert.level)

        // Audio: silenciado si está en modo silencio háptico o si hay llamada entrante (WARN)
        if (isSilentHapticMode) return
        if (hasAudioFocusTransientLoss && alert.level != RiskLevel.DANGER) return
        if (hasAudioFocusTransientLoss && alert.level == RiskLevel.DANGER) {
            // En llamada entrante, la matriz de resiliencia silencia locuciones para no tapar la llamada
            return
        }

        val soundId = when {
            alert.classId == AERIAL_CLASS_ID -> soundCuidadoArriba
            alert.level == RiskLevel.DANGER -> soundMuyCerca
            else -> soundObstaculoFrente
        }

        val (leftVol, rightVol) = when (alert.sector) {
            Sector.LEFT -> 1.0f to 0.25f
            Sector.CENTER -> 1.0f to 1.0f
            Sector.RIGHT -> 0.25f to 1.0f
        }

        if (isEscalation && lastStreamId != 0) {
            soundPool.stop(lastStreamId)
        }
        lastStreamId = soundPool.play(soundId, leftVol, rightVol, 1, 0, 1.0f)
    }

    fun playModoActivo() {
        if (!isSilentHapticMode && !hasAudioFocusTransientLoss) {
            lastStreamId = soundPool.play(soundModoActivo, 1.0f, 1.0f, 1, 0, 1.0f)
        }
        vibrateOneShot(durationMs = 80L, amplitude = 160)
    }

    fun playModoPausa(watchdogTripleVibration: Boolean = false) {
        if (!isSilentHapticMode && !hasAudioFocusTransientLoss) {
            lastStreamId = soundPool.play(soundModoPausa, 1.0f, 1.0f, 1, 0, 1.0f)
        }
        if (watchdogTripleVibration) {
            vibratePattern(longArrayOf(0, 90, 70, 90, 70, 90))
        } else {
            vibrateOneShot(durationMs = 120L, amplitude = 180)
        }
    }

    fun playCamaraCubiertaIfDue() {
        val now = SystemClock.elapsedRealtime()
        if (now - lastLensBlockedAudioMs < LENS_BLOCKED_COOLDOWN_MS) return
        lastLensBlockedAudioMs = now

        vibratePattern(longArrayOf(0, 100, 80, 100))
        if (!isSilentHapticMode && !hasAudioFocusTransientLoss) {
            lastStreamId = soundPool.play(soundCamaraCubierta, 1.0f, 1.0f, 1, 0, 1.0f)
        }
    }

    private fun triggerHapticForAlert(level: RiskLevel) {
        when (level) {
            RiskLevel.WARN -> vibrateOneShot(durationMs = 90L, amplitude = 150)
            RiskLevel.DANGER -> vibratePattern(longArrayOf(0, 160, 70, 220))
            RiskLevel.SAFE -> Unit
        }
    }

    private fun vibrateOneShot(durationMs: Long, amplitude: Int) {
        val vib = vibrator ?: return
        if (!vib.hasVibrator()) return
        vib.vibrate(VibrationEffect.createOneShot(durationMs, amplitude.coerceIn(1, 255)))
    }

    private fun vibratePattern(timings: LongArray) {
        val vib = vibrator ?: return
        if (!vib.hasVibrator()) return
        vib.vibrate(VibrationEffect.createWaveform(timings, -1))
    }

    override fun close() {
        runCatching { audioManager.abandonAudioFocusRequest(focusRequest) }
        runCatching { soundPool.release() }
    }

    companion object {
        private const val MAX_STREAMS = 2
        private const val ALERT_COOLDOWN_MS = 2000L
        private const val LENS_BLOCKED_COOLDOWN_MS = 6000L
        private const val AERIAL_CLASS_ID = 0

        private fun resolveVibrator(context: Context): Vibrator? {
            return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                val vm = context.getSystemService(Context.VIBRATOR_MANAGER_SERVICE) as? VibratorManager
                vm?.defaultVibrator
            } else {
                @Suppress("DEPRECATION")
                context.getSystemService(Context.VIBRATOR_SERVICE) as? Vibrator
            }
        }
    }
}
