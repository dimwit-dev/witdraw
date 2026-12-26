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

  /** A model declared in this scope; what a model is, see [[witdraw.Model]],
    * the one outside all models, in Model.scala. Its `Prefix` is this scope's, with the
    * axes the model adds itself, if any, see [[Scope.AxesOf]]: none for an
    * ordinary model or a [[Part]], the axis `L` for a [[RepeatedScope]], e.g.
    * a [[witdraw.Plate]].
    */
  trait Model extends ModelBase:
    type Prefix = Tuple.Concat[Scope.this.Prefix, Scope.AxesOf[this.type]]
    override private[witdraw] def declaredIn: Option[Scope] = Some(Scope.this)
    // implements the member of Part that makes an object extend Model too
    private[witdraw] def alsoExtendModel: Scope = Scope.this

object Scope:
  /** The scope outside all models. */
  object Root extends Scope:
    type Prefix = EmptyTuple
    def path = Nil

  given root: Scope = Root

  /** The axes a model of type `M` adds in front of the sites declared in it:
    * the axis `L` for a [[RepeatedScope]], e.g. a [[witdraw.Plate]], none for
    * any other model. A [[Part]] is matched first, so that an instance that
    * is not an object, e.g. `new Linear with Model`, whose type does not rule
    * out that it is also repeated, still adds none: a part is never repeated.
    */
  type AxesOf[M] = M match
    case Part => EmptyTuple
    case RepeatedScope[l] => Tuple1[l]
    case _ => EmptyTuple
