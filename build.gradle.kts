import com.github.jengelman.gradle.plugins.shadow.tasks.ShadowJar
import io.gitlab.arturbosch.detekt.Detekt
import org.jetbrains.kotlin.gradle.dsl.JvmTarget
import org.jlleitschuh.gradle.ktlint.reporter.ReporterType

plugins {
    kotlin("jvm") version "2.5.0"
    kotlin("plugin.serialization") version "2.5.0"
    java
    id("com.gradleup.shadow") version "9.6.1"
    jacoco
    id("org.jetbrains.dokka") version "2.3.1"
    id("io.gitlab.arturbosch.detekt") version "1.23.8"
//    id("com.github.sherter.google-java-format") version "0.9"
//    kotlin("jupyter.api") version "0.10.1-8"
    id("com.github.jk1.dependency-license-report") version "3.1.6"
    id("com.github.spotbugs") version "6.5.15"
    id("com.diffplug.spotless") version "8.12.0"
    id("org.jlleitschuh.gradle.ktlint") version "15.0.1"
    application
}

group = "jp.live.ugai"
version = "1.0-SNAPSHOT"
val v = "0.41.0"
val pytorchVersion = providers.gradleProperty("pytorchVersion").orElse("2.5.1").get()
val pytorchCudaFlavor =
    when (pytorchVersion) {
        "2.5.1" -> "cu124"
        "2.7.1" -> "cu128"
        "2.16.0" -> "cu132"
        else -> error("pytorchVersion must be 2.5.1, 2.7.1, or 2.16.0.")
    }
val visibleDevices = providers.environmentVariable("CUDA_VISIBLE_DEVICES").orNull
val cudaAvailable by lazy {
    visibleDevices !in listOf("", "-1", "NoDevFiles") &&
        runCatching {
            providers
                .exec {
                    commandLine("nvidia-smi", "-L")
                    isIgnoreExitValue = true
                }.standardOutput.asText
                .get()
                .contains("GPU ")
        }.getOrDefault(false)
}
val pytorchFlavor = providers.gradleProperty("pytorchFlavor").orNull ?: if (cudaAvailable) pytorchCudaFlavor else "cpu"
require(pytorchFlavor == "cpu" || pytorchFlavor == pytorchCudaFlavor) {
    "pytorchFlavor must be cpu or $pytorchCudaFlavor for PyTorch $pytorchVersion."
}

if (pytorchVersion == "2.16.0") {
    val libtorchPath = providers.environmentVariable("PYTORCH_LIBRARY_PATH").orNull
    require(!libtorchPath.isNullOrBlank()) {
        "Set PYTORCH_LIBRARY_PATH to the LibTorch 2.16.0 lib directory. See README.md."
    }
    val libtorch = file(libtorchPath)
    val buildVersion = libtorch.parentFile.resolve("build-version")
    require(buildVersion.isFile && buildVersion.readText().trim() == "$pytorchVersion+$pytorchFlavor") {
        "PYTORCH_LIBRARY_PATH must point to the lib directory from LibTorch $pytorchVersion+$pytorchFlavor."
    }
    require(libtorch.resolve("libtorch.so").isFile && libtorch.resolve("$v-libdjl_torch.so").isFile) {
        "Build the matching DJL JNI with scripts/build-pytorch-2.16-jni.sh. See README.md."
    }
}

repositories {
    mavenCentral()
    maven {
        url = uri("https://oss.sonatype.org/content/repositories/snapshots/")
    }
}

dependencies {
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-core-jvm:1.11.0")
    implementation("ai.djl:basicdataset:$v")
    implementation("ai.djl:api:$v")
//    implementation("ai.djl.mxnet:mxnet-engine:$v")
    implementation("ai.djl.pytorch:pytorch-engine:$v")
    implementation("ai.djl.pytorch:pytorch-model-zoo:$v")
    implementation("ai.djl.huggingface:tokenizers:$v")
    if (pytorchVersion != "2.16.0") {
        runtimeOnly("ai.djl.pytorch:pytorch-jni:$pytorchVersion-$v")
        // DJL downloads the cu128 Linux runtime on first use.
        if (pytorchFlavor != "cu128") {
            runtimeOnly("ai.djl.pytorch:pytorch-native-$pytorchFlavor:$pytorchVersion:linux-x86_64")
        }
    }
    implementation("org.slf4j:slf4j-simple:2.0.20")
//    implementation(kotlin("stdlib"))
    implementation("com.opencsv:opencsv:5.12.0")
    testImplementation("org.junit.jupiter:junit-jupiter-api:6.1.3")
    testRuntimeOnly("org.junit.jupiter:junit-jupiter-engine:6.1.3")
    testRuntimeOnly("org.junit.platform:junit-platform-launcher:6.1.3")
}

application {
    mainClass.set("jp.live.ugai.tugraph.RunEmbedding")
    applicationDefaultJvmArgs = listOf("-DPYTORCH_VERSION=$pytorchVersion", "-DPYTORCH_FLAVOR=$pytorchFlavor")
}

tasks {
    compileKotlin {
        compilerOptions.jvmTarget.set(JvmTarget.JVM_17)
    }

    compileTestKotlin {
        compilerOptions.jvmTarget.set(JvmTarget.JVM_17)
    }

    compileJava {
        options.encoding = "UTF-8"
        sourceCompatibility = "17"
        targetCompatibility = "17"
    }

    compileTestJava {
        options.encoding = "UTF-8"
        sourceCompatibility = "17"
        targetCompatibility = "17"
    }

    withType<JavaExec>().configureEach {
        systemProperty("PYTORCH_VERSION", pytorchVersion)
        systemProperty("PYTORCH_FLAVOR", pytorchFlavor)
    }

    test {
        systemProperty("PYTORCH_VERSION", pytorchVersion)
        systemProperty("PYTORCH_FLAVOR", pytorchFlavor)
        useJUnitPlatform()
        finalizedBy(jacocoTestReport) // report is always generated after tests run
    }

    withType<Detekt>().configureEach {
        // Target version of the generated JVM bytecode. It is used for type resolution.
        jvmTarget = "17"
        reports {
            // observe findings in your browser with structure and code snippets
            html.required.set(true)
            // checkstyle like format mainly for integrations like Jenkins
            xml.required.set(true)
            // similar to the console output, contains issue signature to manually edit baseline files
            txt.required.set(true)
            // standardized SARIF format (https://sarifweb.azurewebsites.net/) to support integrations
            // with Github Code Scanning
            sarif.required.set(true)
        }
    }

    check {
        dependsOn("ktlintCheck")
    }

    jacocoTestReport {
        dependsOn(test) // tests are required to run before generating the report
        reports {
            xml.required.set(true)
        }
    }

    withType<ShadowJar> {
        manifest {
            attributes["Main-Class"] = application.mainClass.get()
        }
    }

    register<JavaExec>("execute") {
        group = "application"
        mainClass.set(
            if (project.hasProperty("mainClass")) {
                project.property("mainClass") as String
            } else {
                application.mainClass.get()
            },
        )
        classpath = sourceSets.main.get().runtimeClasspath
    }
}

ktlint {
    verbose.set(true)
    version.set("2.0.0")
    outputToConsole.set(true)
    coloredOutput.set(true)
    reporters {
        reporter(ReporterType.CHECKSTYLE)
        reporter(ReporterType.JSON)
        reporter(ReporterType.HTML)
    }
    filter {
        exclude("**/style-violations.kt")
    }
}

detekt {
    buildUponDefaultConfig = true // preconfigure defaults
    allRules = false // activate all available (even unstable) rules.
    // point to your custom config defining rules to run, overwriting default behavior
    config.from(files("$projectDir/config/detekt.yml"))
//    baseline = file("$projectDir/config/baseline.xml") // a way of suppressing issues before introducing detekt
}

spotbugs {
    ignoreFailures.set(true)
}

jacoco {
    toolVersion = "0.8.16"
//    reportsDirectory.set(layout.buildDirectory.dir("customJacocoReportDir"))
}

spotless {
    java {
        target("src/*/java/**/*.java")
        targetExclude("src/jte-classes/**/*.java", "jte-classes/**/*.java")
        // Use the default importOrder configuration
        importOrder()
        removeUnusedImports()

        // Choose one of these formatters.
        googleJavaFormat(if (JavaVersion.current() == JavaVersion.VERSION_25) "2.0.0" else "1.28.0")
        formatAnnotations() // fixes formatting of type annotations, see below
    }
}
