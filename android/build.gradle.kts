plugins {
    id("com.android.application") version "8.7.3" apply false
    id("org.jetbrains.kotlin.android") version "2.0.21" apply false
}

// Evita bloqueos de OneDrive y rutas con caracteres no-ASCII en el classpath de tests
subprojects {
    layout.buildDirectory.set(
        file("${System.getProperty("java.io.tmpdir")}/alerta-peatonal-build/${project.name}")
    )
}
