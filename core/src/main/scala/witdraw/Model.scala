package witdraw

/** Where a site or a model is declared: the path of names of the [[Model]]s
  * around it. Sites declared outside any model are in [[Scope.root]], with an
  * empty path.
  */
trait Scope:
  def path: List[String]

object Scope:
  /** The scope outside all models. */
  given root: Scope with
    def path = Nil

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
trait Model(using parent: Scope) extends Scope:
  def name: String = getClass.getSimpleName.stripSuffix("$")
  def path: List[String] = parent.path :+ name

  /** Sites and models declared in this model's body are inside it. */
  protected given Scope = this

  override def toString: String = s"Model(${path.mkString(".")})"
