# LiteRT / TFLite keep rules
-keep class com.google.ai.edge.litert.** { *; }
-dontwarn com.google.ai.edge.litert.**

# CameraX / Camera2Interop
-keep class androidx.camera.** { *; }
-dontwarn androidx.camera.**

# Modelos de dominio y servicio
-keep class com.alerta.peatonal.domain.model.** { *; }
-keep class com.alerta.peatonal.service.DetectionForegroundService { *; }
