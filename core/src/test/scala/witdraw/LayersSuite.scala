package witdraw

import java.nio.file.{Files, Path}
import scala.jdk.CollectionConverters.*

/** The core, the package `witdraw` itself, does not depend on what is built on
  * it, and each package only uses those below it.
  */
class LayersSuite extends munit.FunSuite:

  private val sources = Path.of("src/main/scala/witdraw")

  /** The packages that the code in a directory, "" for the core, may not use. */
  private val forbidden = Seq(
    "" -> Seq("repeat", "marginal", "inference", "distributions"),
    "distributions" -> Seq("repeat", "marginal", "inference"),
    "repeat" -> Seq("marginal", "inference", "distributions"),
    "marginal" -> Seq("inference", "distributions"),
    "inference" -> Seq("repeat", "marginal", "distributions")
  )

  /** The code of a file, without comments and strings. */
  private def code(file: Path): String =
    Files.readString(file)
      .replaceAll("(?s)/\\*.*?\\*/", "")
      .replaceAll("\"(\\\\.|[^\"\\\\\n])*\"", "\"\"")
      .replaceAll("//.*", "")

  /** The first use of one of `packages` in `code`: an import or a qualified
    * name, e.g. `inference.Latent`.
    */
  private def firstUse(packages: Seq[String], code: String): Option[String] =
    s"(?<![\\w.])(witdraw\\.)?(${packages.mkString("|")})\\.[\\w{*]".r.findFirstIn(code)

  test("a use of a package is found"):
    val packages = Seq("repeat", "inference")
    for used <- Seq("import witdraw.inference.Latent", "import repeat.{Plate, Markov}", "x: inference.Chain[P, I]") do
      assert(firstUse(packages, used).isDefined, used)
    for unused <- Seq("import witdraw.Model", "point.repeat(Axis[Data] -> n)", "import dimwit.inference.X") do
      assert(firstUse(packages, unused).isEmpty, unused)

  for (dir, packages) <- forbidden do
    val name = if dir.isEmpty then "the core" else s"witdraw.$dir"
    test(s"$name does not use ${packages.mkString(", ")}"):
      val files = Files.list(sources.resolve(dir)).iterator.asScala.filter(_.toString.endsWith(".scala")).toSeq
      assert(files.nonEmpty, s"no sources in ${sources.resolve(dir).toAbsolutePath}")
      for file <- files; use <- firstUse(packages, code(file)) do fail(s"$file uses $use...")
