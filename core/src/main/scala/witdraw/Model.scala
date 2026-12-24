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
    override private[witdraw] def declaredIn: Option[Scope] = Some(Scope.this)
    // implements the member of Part that makes an object extend Model too
    private[witdraw] def alsoExtendModel: Scope = Scope.this

  /** A plate declared in this scope: it adds the axis `L`, see [[witdraw.Plate]]. */
  trait Plate[L] extends PlateBase[L]:
    type Prefix = Tuple.Concat[Scope.this.Prefix, Tuple1[L]]
    override private[witdraw] def declaredIn: Option[Scope] = Some(Scope.this)

object Scope:
  /** The scope outside all models. */
  object Root extends Scope:
    type Prefix = EmptyTuple
    def path = Nil

  given root: Scope = Root

/** A model: it owns its random variables, its sites, and samples them in its
  * `apply`, the joint distribution of its sites given its inputs. An object
  * that is a model always extends `Model`.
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
  * A larger model is built from models. A model used more than once is
  * written as a trait that extends [[Part]], and each object that extends it,
  * and `Model`, is one instance, with its own sites:
  * {{{
  * trait Linear extends Part:
  *   object Intercept extends Site[Tensor0[Float32]]
  *   def apply(x: Tensor2[Patient, Feature, Float32])(using ProbContext) = ...
  *
  * trait Outcome extends Part:
  *   object mean extends Linear, Model
  *   object scale extends Linear, Model
  *
  * object locationScale extends Model:
  *   object bloodPressure extends Outcome, Model
  *   object cholesterol extends Outcome, Model
  *
  * locationScale.bloodPressure.mean.Intercept.name
  * // "locationScale.bloodPressure.mean.Intercept"
  * }}}
  *
  * A model can return a typed record of its values with its output, so that
  * the result of a larger model, and so every prior and posterior sample,
  * carries it:
  * {{{
  * trait Linear extends Part:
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
  * e.g. `trait Linear(priorScale: Float) extends Part` and
  * `object mean extends Linear(1f), Model`.
  * Data is an argument of its methods, e.g. `mean(x)`, not of the instance:
  * each new instance has new sites.
  *
  * An instance that is not an object, e.g. one of several created in a loop,
  * needs an explicit name:
  * `new Linear with Model { override def name = s"region$i" }`.
  */
type Model = Scope.Root.Model

/** A model written once, as a trait, and used as several models: each object
  * that extends it, and `Model`, is one of them, with its own sites. The
  * `Model` an object extends is that of the place it is declared in, so a
  * part can be used anywhere, also in a [[witdraw.Plate]], and its sites have
  * the type of that place. An object that extends a part but not `Model` is
  * a compile error.
  */
trait Part extends ModelBase:
  // implemented only by Model: the compile error for an object that extends
  // a part but not Model names this member
  private[witdraw] def alsoExtendModel: Scope

/** What all models have in common: a name, a path, and a scope for what is
  * declared inside them.
  */
trait ModelBase(using parent: Scope) extends Scope:
  def name: String = getClass.getSimpleName.stripSuffix("$")
  def path: List[String] = parent.path :+ name

  override private[witdraw] def parentScope: Option[Scope] = Some(parent)

  /** The scope whose inner `Model` or `Plate` this model extends, which fixes
    * its `Prefix`: the scope it is declared in, or [[Scope.Root]] for an
    * instance of a trait that extends the top-level [[Model]].
    */
  private[witdraw] def declaredIn: Option[Scope] = None

  /** Sites and models declared in this model's body are inside it. */
  protected given Scope = this

  override def toString: String = s"Model(${path.mkString(".")})"
