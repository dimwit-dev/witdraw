ThisBuild / version := "0.2-SNAPSHOT"
ThisBuild / scalaVersion := "3.9.0"
ThisBuild / organization := "ch.contrafactus"
ThisBuild / versionScheme := Some("early-semver")
ThisBuild / resolvers += "Central Portal Snapshots" at "https://central.sonatype.com/repository/maven-snapshots/"

// Publishing to Sonatype Central. The `ch.contrafactus` namespace is verified once for the whole
// organisation, so witdraw needs no verification of its own.
ThisBuild / sonatypeCredentialHost := "central.sonatype.com"
ThisBuild / publishTo := {
  if (isSnapshot.value)
    Some(
      "central-snapshots" at "https://central.sonatype.com/repository/maven-snapshots/"
    )
  else
    sonatypePublishToBundle.value
}
ThisBuild / homepage := Some(url("https://github.com/dimwit-dev/witdraw"))
ThisBuild / licenses := List(
  "Apache-2.0" -> url("https://www.apache.org/licenses/LICENSE-2.0")
)
ThisBuild / scmInfo := Some(
  ScmInfo(
    url("https://github.com/dimwit-dev/witdraw"),
    "scm:git@github.com:dimwit-dev/witdraw.git"
  )
)
ThisBuild / developers := List(
  Developer(
    id = "dimwit-dev",
    name = "WitDraw Contributors",
    email = "",
    url = url("https://github.com/dimwit-dev")
  )
)

// Publishes `core` only.
addCommandAlias(
  "sonaUploadCore",
  "; project core; sonatypeCentralUpload; project root"
)

import scala.concurrent.duration.DurationInt

// Re-check snapshot dependencies (e.g. dimwit-core) on every `update` instead of once every 24h.
// csrConfiguration is project-scoped, so each project has to include this.
lazy val refreshSnapshots =
  csrConfiguration := csrConfiguration.value.withTtl(Some(0.seconds))

// Lets the compiler see a project's own resources, which VegaPlot.fromResource reads at compile time.
lazy val resourcesAtCompileTime =
  Compile / unmanagedClasspath += Attributed.blank(
    (Compile / resourceDirectory).value
  )

resolvers += Resolver.defaultLocal

// Tests run many small programs, for which compiling costs more than running: the CPU is faster than
// the GPU here, and JAX keeps what it compiled for the next run. `JAX_PLATFORMS=cuda sbt core/test`
// tests on the GPU; `clean` drops the cache.
lazy val fastJaxInTests =
  Test / envVars ++= Map(
    "JAX_PLATFORMS" -> sys.env.getOrElse("JAX_PLATFORMS", "cpu"),
    "JAX_COMPILATION_CACHE_DIR" -> sys.env.getOrElse(
      "JAX_COMPILATION_CACHE_DIR",
      (target.value / "jax-cache").getAbsolutePath
    ),
    "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS" -> "0"
  )

lazy val root = (project in file("."))
  .aggregate(core, plots, examples)
  .settings(
    refreshSnapshots,
    name := "witdraw-root",
    publish / skip := true,
    publishLocal / skip := true,
    publishArtifact := false
  )

lazy val core = (project in file("core"))
  .settings(
    refreshSnapshots,
    fastJaxInTests,
    name := "witdraw-core",
    description := "Typed probabilistic programming for Scala 3, built on DimWit",
    libraryDependencies ++= Seq(
      "ch.contrafactus" %% "dimwit-core" % "0.4-SNAPSHOT",
      "org.scalameta" %% "munit" % "1.0.0" % Test
    ),
    Compile / packageSrc / publishArtifact := true,
    Compile / packageDoc / publishArtifact := true,
    fork := true
  )

lazy val plots = (project in file("plots"))
  .dependsOn(core)
  .settings(
    refreshSnapshots,
    resourcesAtCompileTime,
    name := "witdraw-plots",
    description := "Plots for WitDraw (MCMC trace plots, forest plots), built on dedav4s",
    libraryDependencies ++= Seq(
      "io.github.quafadas" %% "dedav4s" % "0.11.1",
      "org.scalameta" %% "munit" % "1.0.0" % Test
    ),
    Compile / packageSrc / publishArtifact := true,
    Compile / packageDoc / publishArtifact := true,
    fork := true
  )

lazy val examples = (project in file("examples"))
  .dependsOn(core, plots)
  .settings(
    refreshSnapshots,
    resourcesAtCompileTime,
    name := "witdraw-examples",
    libraryDependencies ++= Seq(
      "org.scala-lang" %% "toolkit" % "0.9.1",
      "io.github.quafadas" %% "scautable" % "0.0.45"
    ),
    fork := true,
    // Don't publish examples
    publish / skip := true,
    publishLocal / skip := true,
    publishArtifact := false,
    run / baseDirectory := (ThisBuild / baseDirectory).value / "examples"
  )

lazy val docs =
  (project in file(".witdraw-docs")) // Hidden folder for sbt metadata
    .dependsOn(core)
    .enablePlugins(MdocPlugin)
    .settings(
      refreshSnapshots,
      name := "witdraw-docs",
      publish / skip := true,
      mdocIn := (ThisBuild / baseDirectory).value / "docs/mdoc",
      mdocOut := (ThisBuild / baseDirectory).value / "docs",
      mdocExtraArguments := Seq("--no-link-hygiene"),
      mdocVariables := Map(
        "VERSION" -> version.value
      ),
      fork := true,
      envVars := (ThisBuild / envVars).value
    )
