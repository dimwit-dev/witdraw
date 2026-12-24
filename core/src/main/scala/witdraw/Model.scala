package witdraw

import dimwit.*

/** Where a site or a model is declared, e.g. the body of a model, which
  * gives it its name. Sites and models are declared with the scope's own inner
  * traits, `Site` and `Model`, so that their types know the scope they are in.
  * Outside all models, the scope is [[Scope.Root]].
  */
trait Scope:

  /** Axes in front of the declared axes of the sites in this scope, when seen
    * from outside, e.g. in `:=`. Empty unless the scope adds axes.
    */
  type Prefix <: Tuple

  def path: List[String]

  /** The scope this one is declared in, at runtime. */
  private[witdraw] def parentScope: Option[Scope] = None

  /** A site declared in this scope: `Site[Tensor[T, V]]` is
    * `ScopedSite[T, V]`.
    */
  type Site[Ten <: Tensor[?, ?]] = Ten match
    case Tensor[t, v] => ScopedSite[t, v]

  /** A site declared in this scope, with values `Tensor[T, V]`. */
  trait ScopedSite[T <: Tuple, V] extends SiteDef[T, V]:

    /** The tensor type of the site seen from outside: [[Value]] with the
      * scope's `Prefix` in front.
      */
    type All = Tensor[Tuple.Concat[Scope.this.Prefix, T], V]

    /** An observation of this site, to pass to [[observe]]. */
    // the type of `value` is written out, not as `All`, so that a type error
    // shows the expected tensor type rather than the alias
    def :=(value: Tensor[Tuple.Concat[Scope.this.Prefix, T], V]): Observation[Tuple.Concat[Scope.this.Prefix, T], V] =
      Observation(this.asInstanceOf[SiteDef[Tuple.Concat[Scope.this.Prefix, T], V]], value)

  /** A model declared in this scope, with the same `Prefix`. */
  trait Model extends ModelBase:
    type Prefix = Scope.this.Prefix

object Scope:
  /** The scope outside all models. */
  object Root extends Scope:
    type Prefix = EmptyTuple
    def path = Nil

  given root: Scope = Root

/** A model: it owns its random variables, its sites, and samples them in its
  * `apply`, the joint distribution of its sites given its inputs.
  * {{{
  * object regression extends Model:
  *   object Alpha extends Site[Tensor0[Float32]]
  *   object Y extends Site[Tensor1[Sample, Float32]]
  *   def apply(x: Tensor2[Sample, Feature, Float32])(using ProbContext) = ...
  *
  * observe(regression.Y := yData)(regression(xData))
  * regression.Y.name   // "regression.Y"
  * }}}
  *
  * A larger model is built from models, its parts. A part used more than
  * once is a trait, and each object that extends it is one instance, with its
  * own sites:
  * {{{
  * trait Linear extends Model:
  *   object Intercept extends Site[Tensor0[Float32]]
  *   def apply(x: Tensor2[Patient, Feature, Float32])(using ProbContext) = ...
  *
  * trait Outcome extends Model:
  *   object mean extends Linear
  *   object scale extends Linear
  *
  * object locationScale extends Model:
  *   object bloodPressure extends Outcome
  *   object cholesterol extends Outcome
  *
  * locationScale.bloodPressure.mean.Intercept.name
  * // "locationScale.bloodPressure.mean.Intercept"
  * }}}
  *
  * A model can return a typed record of its values with its output, so that
  * the result of a larger model, and so every prior and posterior sample,
  * carries it:
  * {{{
  * trait Linear extends Model:
  *   object Intercept extends Site[Tensor0[Float32]]
  *   object Weights extends Site[Tensor1[Feature, Float32]]
  *   def apply(x: Tensor2[Patient, Feature, Float32])(using ProbContext) =
  *     val intercept = Intercept ~ Normal(0f, 1f)
  *     val weights = Weights ~ ...
  *     (output = x.dot(Axis[Feature])(weights) +! intercept, values = Linear.Values(intercept, weights))
  *
  * object Linear:
  *   case class Values(intercept: Tensor0[Float32], weights: Tensor1[Feature, Float32])
  * }}}
  * A record of tensors like `Linear.Values` is a `TensorTree`, so it can be
  * averaged, saved or mapped over as a whole.
  *
  * A model is named like a site, after its object, and is inside the model
  * in whose body it is declared. Parameters of a model are trait parameters,
  * e.g. `trait Linear(priorScale: Float)` and `object mean extends Linear(1f)`.
  * Data is an argument of its methods, e.g. `mean(x)`, not of the instance:
  * each new instance has new sites.
  *
  * An instance that is not an object, e.g. one of several created in a loop,
  * needs an explicit name: `new Linear { override def name = s"region$i" }`.
  */
type Model = Scope.Root.Model

/** What all models have in common: a name, a path, and a scope for what is
  * declared inside them.
  */
trait ModelBase(using parent: Scope) extends Scope:
  def name: String = getClass.getSimpleName.stripSuffix("$")
  def path: List[String] = parent.path :+ name

  override private[witdraw] def parentScope: Option[Scope] = Some(parent)

  /** Sites and models declared in this model's body are inside it. */
  protected given Scope = this

  override def toString: String = s"Model(${path.mkString(".")})"
