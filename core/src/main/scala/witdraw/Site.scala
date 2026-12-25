package witdraw

import dimwit.*
import dimwit.stats.Distribution
import dimwit.tensor.{Labels, Tensor}

/** A named random variable of a model, written with the tensor type of its
  * values. Declare a site as an object; its name is the object's name:
  * {{{
  * object Beta extends Site[Tensor1[Feature, Float32]]
  * }}}
  *
  * Inside a model, `Beta ~ dist` says that the site is distributed according to
  * `dist`. Outside, `Beta := value` creates an [[Observation]] for [[observe]].
  *
  * Sites are compared by identity: two different objects are two different
  * sites, even if they have the same name. The name is only used for display,
  * e.g. in error messages. A site declared inside a [[Model]] is named by the
  * model's path, e.g. `regression.Alpha`.
  *
  * Inside a model, `Site` is the model's own, see [[Scope.Site]]; this one is
  * for sites outside any model.
  */
type Site[Ten <: Tensor[?, ?]] = Scope.Root.Site[Ten]

/** The trait behind [[Site]]: every site is a `SiteDef[T, V]`, with values
  * `Tensor[T, V]`. Code that works with any site uses `SiteDef[T, V]` or
  * `SiteDef[?, ?]`.
  */
trait SiteDef[T <: Tuple, V](using val labels: Labels[T], owner: Scope):
  def name: String =
    (owner.path :+ getClass.getSimpleName.stripSuffix("$")).mkString(".")

  /** The scope the site is declared in. */
  private[witdraw] def scope: Scope = owner

  /** The tensor type of this site, e.g. `Beta.Value` in a parameter record. */
  type Value = Tensor[T, V]

  /** This site is distributed according to `dist`. Returns the site's value:
    * drawn from `dist`, or an observed value, depending on the handlers and the
    * interpreter that run the model.
    *
    * The [[Support]] of `dist` is looked up for its static type `D`, see
    * [[SupportOf]].
    */
  infix def ~[D <: Distribution[T, V]](dist: D)(using
      ctx: ProbContext,
      supportOf: SupportOf[D, T, V] = SupportOf.unknown[D, T, V]
  ): Tensor[T, V] =
    ctx.sample(
      SampleStatement(this, dist, supportOf(dist), value = None)
    )

  override def toString: String = s"Site($name)"

/** A value for a site, created with `site := value`. */
case class Observation[T <: Tuple, V](site: SiteDef[T, V], value: Tensor[T, V])

/** Values of sites, e.g. of one run of a model, recorded by [[withTrace]]. */
trait SiteValues:
  /** The value of `site`. */
  def apply[T <: Tuple, V](site: SiteDef[T, V]): Tensor[T, V]

/** The model's result at a `P`, e.g. at the parameters of a [[Latent]], whose
  * model returns an `A`. What the model still draws there, e.g. the sites
  * summed out with [[marginalize]], it draws with `key`.
  */
trait ModelResult[P, +A]:
  def result(p: P, key: dimwit.random.Random.Key): A
