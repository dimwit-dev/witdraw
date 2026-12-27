package witdraw
package repeat

import dimwit.*
import dimwit.random.Random
import dimwit.stats.{Distribution, LogProb}
import dimwit.tensor.Labels
import dimwit.tensortree.TensorTree
import me.shadaj.scalapy.py

/** What plates and Markov chains have in common: a scope whose code is
  * written once and repeated along the axis `L`, each repetition with its own
  * values of the sites declared in it. Seen from outside, those sites have
  * `L` in front of their axes, see [[Scope.AxesOf]].
  *
  * Like a [[Part]], it is declared as an object that also extends `Model`,
  * which places it, e.g. `object point extends Plate[Data], Model`, and it
  * can be written once, as a trait, and used in several places. It is never a
  * part as well.
  */
trait RepeatedScope[L](using val axisLabel: Label[L]) extends AddsAxis[L]:

  /** What the scope is called in errors, e.g. "plate". */
  protected def kind: String

  /** What one repetition is called in errors, e.g. "item". */
  protected def unit: String

  /** How the code is repeated, for errors, e.g. "repeat(...)". */
  protected def example: String

  /** Whether other repeated scopes may be declared inside this one, e.g. a
    * plate in a plate.
    */
  protected def mayContainRepeated: Boolean

  /** Checks a statement of the code of one repetition: its site must be
    * declared in this scope, or in a model declared in it, and the type of
    * every model on the way, which fixes the axes around it, must agree with
    * where it is declared. If there are repeated scopes on the way, the
    * outermost of them must have sent the statement, with all its
    * repetitions: their code must not run directly in the code of this one.
    */
  private[witdraw] def checkInside(statement: SampleStatement[?, ?]): Unit =
    val site = statement.site
    val name = path.mkString(".")
    def outside = IllegalArgumentException(
      s"Site '${site.name}' is sampled inside $kind '$name', but it is not declared in the $kind, " +
        s"so it would be sampled once for every $unit. Sample it outside the $kind and pass its value in, " +
        s"or declare it in the $kind."
    )
    // the scopes from the site's up to, without, this one
    val scopes = Iterator
      .iterate(Option(site.scope))(_.flatMap(_.parentScope))
      .takeWhile(_.exists(_ ne this))
      .flatten
      .toVector
    val last = scopes.lastOption.getOrElse(site.scope)
    val reachesHere = (site.scope eq this) || last.parentScope.exists(_ eq this)
    if !reachesHere then throw outside
    scopes.foreach:
      case r: RepeatedScope[?] if !mayContainRepeated =>
        throw UnsupportedOperationException(
          s"Site '${site.name}' is in ${r.kind} '${r.path.mkString(".")}', inside $kind '$name': " +
            s"a ${r.kind} inside a $kind is not supported yet."
        )
      case m: ModelBase =>
        if !m.declaredIn.exists(d => m.parentScope.exists(_ eq d)) then
          val fix = m match
            case _: RepeatedScope[?] => "Let the trait not extend Model"
            case _                   => "Make the trait extend Part instead"
          throw IllegalArgumentException(
            s"Model '${m.path.mkString(".")}' is declared in $kind '$name', but it is an instance of a trait " +
              s"that extends Model, which describes a model outside all ${kind}s: its sites would have the wrong " +
              s"type outside the $kind. $fix, and write: object ${m.name} extends <the trait>, Model"
          )
      case _ => throw outside
    val sender = statement.distribution match
      case d: PerEntry[?, ?, ?] => Some(d.owner)
      case _                    => None
    for r <- scopes.collect { case r: RepeatedScope[?] => r }.lastOption if !sender.exists(_ eq r) do
      throw IllegalArgumentException(
        s"Site '${site.name}' is in ${r.kind} '${r.path.mkString(".")}', but its code runs directly in $kind " +
          s"'$name', not for every ${r.unit} of the ${r.kind}: call it through the ${r.kind}, e.g. " +
          s"${r.name}.${r.example}."
      )

  /** The code of one repetition, run for `extent.size` repetitions by a
    * [[SiteBySite]] runner, each with its own values: the handlers and the
    * interpreter outside see each site declared here once, with all
    * repetitions stacked along `L`, as an ordinary site whose distribution is
    * the site's distribution lifted along `L` (see [[lifted]]). So they need
    * not know about plates or chains: `observe` sets the whole site,
    * `ForwardSampler` draws it, `withTrace` records it.
    *
    * How the repetitions are run, all at once or one after another, is up to
    * the runner, see [[SiteBySite.runEntries]]. Each repetition has values
    * of its own, and draws independently.
    */
  protected abstract class Stacked[A](extent: AxisExtent[L], outer: ProbContext) extends SiteBySite[A](outer):
    protected def weighs: Boolean = false

    protected def own[T <: Tuple, V](statement: SampleStatement[T, V], entry: py.Dynamic): Option[Tensor[T, V]] =
      checkInside(statement)
      None

    /** Sends the site out, all repetitions stacked, with its lifted distribution
      * and support.
      */
    protected def send(u: Unknown, out: Out): Unit =
      val site = u.site.asInstanceOf[SiteDef[Tuple, Any]]
      given Labels[Tuple] = site.labels
      // outside, the site is the same object, with all repetitions stacked
      val whole = site.asInstanceOf[SiteDef[L *: Tuple, Any]]
      val tree = TensorTree.tensor[L *: Tuple, Any]
      val value = if u.observed then Some(tree.fromPyTree(out.observed)) else None
      val support = liftedSupport(u.support.asInstanceOf[Support[Tuple, Any]], out.bounds)
      val v = outer.sample(SampleStatement(whole, lifted(site, known.toMap, u.reordered), support, value))
      known(site) = tree.toPyTree(v).as[py.Dynamic]

    /** The support of a site, all repetitions stacked, from its support in one repetition
      * and its bounds in every repetition, see [[SiteBySite.boundsOf]]: the same kind of
      * support, with stacked bounds, and every repetition on the simplex for a
      * simplex. Other supports are unknown, so such a site cannot be latent.
      */
    private def liftedSupport[T <: Tuple: Labels, V](
        support: Support[T, V],
        bounds: py.Dynamic
    ): Support[L *: T, V] =
      val lifted: Support[?, ?] = SiteBySite.withBounds(support, bounds, TensorTree.tensor[L *: T, V]).getOrElse:
        support match
          case s: Support.Simplex[lx, ?] =>
            given Label[lx] = s.label
            Support.Rowwise[L, lx, V](Support.Simplex[lx, V]())
          case _ => Support.Unknown[L *: T, V]()
      lifted.asInstanceOf[Support[L *: T, V]]

    /** The distribution of `site`, all repetitions stacked: each repetition
      * drawn from the site's distribution in it, given the
      * values of the sites before it, `before`. It is `reordered` if the
      * site's distribution is, see [[MaybeReordered]].
      */
    private def lifted[T <: Tuple, V](
        site: SiteDef[T, V],
        before: Map[SiteDef[?, ?], py.Dynamic],
        reordered: Boolean
    ): Distribution[L *: T, V] =
      given Labels[T] = site.labels
      val whole = TensorTree.tensor[L *: T, V]
      new PerEntry[L, T, V](RepeatedScope.this, reordered):
        def sample(k: Random.Key): Tensor[L *: T, V] =
          val keys = TensorTree.tensor[Tuple1[L], Random.Key].toPyTree(k.splitToTensor(extent))
          whole.fromPyTree(runEntries(before, Target.Draw(site, keys.as[py.Dynamic]))._1.target)

        def logProbs(x: Tensor[L *: T, V]): Tensor1[L, Float32] =
          val xs = whole.toPyTree(x).as[py.Dynamic]
          TensorTree.tensor[Tuple1[L], Float32]
            .fromPyTree(runEntries(before, Target.Score(site, xs))._1.target)

/** The distribution of a site of a [[RepeatedScope]], all repetitions stacked
  * along `L`, which also gives the log-density of each repetition: e.g. to
  * sum out a site of a plate, the items are treated one by one.
  *
  * @param owner
  *   the scope whose repetitions these are; if it is inside another one, the
  *   distribution that arrives outside is that of the outer scope
  * @param reordered
  *   see [[MaybeReordered]]
  */
private[witdraw] abstract class PerEntry[L: Label, T <: Tuple, V](
    val owner: RepeatedScope[?],
    val reordered: Boolean
)(using Labels[L *: T])
    extends Distribution[L *: T, V],
      MaybeReordered:
  /** The log-density of each repetition; [[logProb]] is their sum. */
  def logProbs(x: Tensor[L *: T, V]): Tensor1[L, Float32]
  final def logProb(x: Tensor[L *: T, V]): Tensor0[LogProb] = LogProb(logProbs(x).sum)
