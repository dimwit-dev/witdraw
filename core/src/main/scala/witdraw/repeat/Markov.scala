package witdraw
package repeat

import dimwit.*
import dimwit.jax.Jax
import dimwit.tensortree.TensorTree
import me.shadaj.scalapy.py
import me.shadaj.scalapy.py.SeqConverters
import scala.NamedTuple.NamedTuple
import scala.annotation.implicitNotFound

/** The context of the code of one step of a [[Markov]] chain. It exists only
  * inside [[Markov.chain]], so that code written for one step cannot run
  * anywhere else.
  */
@implicitNotFound(
  "This is the code of one step of a Markov chain: it runs only inside the chain's chain(...), e.g. step.chain(Axis[Time] -> n)(first = ..., next = ...)."
)
trait StepContext extends ProbContext

/** The context of the code of a step after the first of a [[Markov]] chain,
  * the `next` of [[Markov.chain]]: it sees the previous step, through
  * [[Markov.prev]].
  */
@implicitNotFound(
  "prev reads the previous step of a Markov chain: only the code of the steps after the first, the `next` of chain(...), sees it."
)
trait NextContext extends StepContext:
  private[witdraw] def previous[T <: Tuple, V](site: SiteDef[T, V]): Tensor[T, V]

/** A part of a model that is repeated along the axis `L`, step after step,
  * each step depending on the one before it: a Markov chain.
  *
  * The code is written for one step, with sites declared per step, as for a
  * [[Plate]]. A chain has two of them: `first`, for the first step, and
  * `next`, for every step after it, which sees the previous step's values of
  * the sites through [[Markov.prev]]:
  * {{{
  * object walk extends Model:
  *   object step extends Markov[Time], Model:
  *     object X extends Site[Tensor0[Float32]]
  *
  *   def apply(n: Int)(using ProbContext) =
  *     step.chain(Axis[Time] -> n)(
  *       first = (x = step.X ~ Normal(0f, 1f)),
  *       next = (x = step.X ~ Normal(step.prev(step.X), Tensor0(1f)))
  *     )
  *
  * observe(walk.step.X := path)   // path: Tensor1[Time, Float32]
  * }}}
  * Seen from outside, a site of the chain has the chain's axis in front, as
  * for a plate.
  *
  * The sites are sent out one at a time, each with all steps stacked, in the
  * order in which a step samples them. So a step may read the previous value
  * of a site sampled before, or of the site being sampled, but not of a site
  * sampled after it: for `y ~ f(prev(z))` with `z` sampled after `y`, the
  * distribution of all `y` would depend on all `z`, which are not known yet.
  * `first` and `next` must sample the same sites, in the same order.
  *
  * A chain can be declared in a [[Plate]], one for every item, but a plate or
  * a chain inside a chain is not supported yet.
  */
trait Markov[L] extends RepeatedScope[L]:

  protected def kind: String = "chain"
  protected def unit: String = "step"
  protected def example: String = "chain(...)"
  protected def mayContainRepeated: Boolean = false

  /** The chain of `extent.size` steps: `first` for the first, and `next` for
    * every step after it, the results stacked along `L`.
    */
  def chain[N <: Tuple, Vs <: Tuple](extent: AxisExtent[L])(
      first: StepContext ?=> NamedTuple[N, Vs],
      next: NextContext ?=> NamedTuple[N, Vs]
  )(using
      outer: ProbContext,
      stepTree: TensorTree[NamedTuple[N, Vs]],
      tree: TensorTree[NamedTuple[N, Tuple.Map[Vs, WithAxis[L]]]]
  ): NamedTuple[N, Tuple.Map[Vs, WithAxis[L]]] =
    require(extent.size >= 1, s"A chain needs at least one step, but has ${extent.size}.")
    tree.fromPyTree(Steps(extent, c => first(using c), c => next(using c), stepTree, outer).run())

  /** The value of `site` in the previous step. */
  def prev[T <: Tuple, V](site: SiteDef[T, V])(using c: NextContext): Tensor[T, V] = c.previous(site)

  /** One call of [[chain]]: its steps, each seeing the values of the
    * previous step. Drawing runs them one after the other, as a step needs
    * the draw before it. Scoring, and the result once all sites have values,
    * runs them all at once: every step's previous values are known.
    */
  private final class Steps[A](
      extent: AxisExtent[L],
      first: StepContext => A,
      next: NextContext => A,
      outTree: TensorTree[A],
      outer: ProbContext
  ) extends Stacked[A](extent, outer):

    def run(): py.Dynamic = sendAll(Some(outTree)).result

    /** The steps, with the sites in `fixed` set to their values: the first
      * step on its own, as it gives the sites a step samples, and the others
      * under `vmap`, if the previous values they may read are known, or else
      * in a `scan`, each step passing its values on to the next.
      */
    protected def runEntries(
        fixed: Map[SiteDef[?, ?], py.Dynamic],
        target: Target,
        resultTree: Option[TensorTree[A]] = None
    ): (Out, Option[Unknown]) =
      val fixedSites = fixed.keys.toVector
      val (targetSite, targetData) = targetParts(target)
      val tuple = py.Dynamic.global.tuple
      val fixedAll = tuple(fixedSites.map(fixed).toPythonCopy)
      def resultOf(a: A): py.Any = resultTree.map(_.toPyTree(a)).getOrElse(py.None)

      // the first step
      var firstUnknown: Option[Unknown] = scala.None
      val run0 = EntryRun(
        py.None.as[py.Dynamic],
        fixedSites,
        Steps.at(fixedAll, 0),
        target,
        Steps.at(targetData, 0),
        u => firstUnknown = Some(u)
      )
      val context0 = new StepContext:
        def sample[T <: Tuple, V](statement: SampleStatement[T, V]): Tensor[T, V] = run0.sample(statement)
      val out0 = run0.output(resultOf(first(context0)))
      val stepSites = run0.values.keys.toVector

      if extent.size == 1 then (Out(Steps.withAxis(out0)), firstUnknown)
      else
        // up to the target, a step may read the previous value of the target,
        // and of the sites with a value: the sites sent out before the target.
        // What it reads after the target does not matter: nothing asked for
        // depends on it
        def checkOrder(site: SiteDef[?, ?], run: EntryRun): Unit = targetSite match
          case Some(t) if site != t && !fixedSites.contains(site) && !run.values.contains(t) =>
            throw IllegalArgumentException(
              s"Site '${t.name}' reads the previous value of '${site.name}', which the chain samples after it. " +
                s"A step may read the previous value of a site sampled before it in the step, or of itself; " +
                s"sample '${site.name}' before '${t.name}'."
            )
          case _ => ()

        var nextUnknown: Option[Unknown] = scala.None
        // one step after the first, from its inputs `x` and the previous value
        // of each of the `stepSites`
        def runNext(x: Jax.PyDynamic, previousOf: Int => py.Dynamic): (EntryRun, py.Dynamic) =
          val run = EntryRun(
            py.None.as[py.Dynamic],
            fixedSites,
            x.bracketAccess(1),
            target,
            x.bracketAccess(2),
            u => nextUnknown = Some(u)
          )
          val context = new NextContext:
            def sample[T <: Tuple, V](statement: SampleStatement[T, V]): Tensor[T, V] = run.sample(statement)
            private[witdraw] def previous[T <: Tuple, V](site: SiteDef[T, V]): Tensor[T, V] =
              checkOrder(site, run)
              stepSites.indexOf(site) match
                case -1 =>
                  throw IllegalArgumentException(
                    s"The next step reads the previous value of '${site.name}', which the first step does not sample."
                  )
                case i => TensorTree.tensor[T, V](using site.labels).fromPyTree(previousOf(i))
          val out = run.output(resultOf(next(context)))
          if run.values.keys.toSet != stepSites.toSet then
            throw IllegalArgumentException(
              s"The first and the next steps of chain '${path.mkString(".")}' sample different sites: " +
                s"${stepSites.map(_.name).mkString(", ")} and ${run.values.keys.map(_.name).mkString(", ")}."
            )
          (run, out)

        val rest = py.Dynamic.global.slice(1, py.None)
        val inputs = Seq[py.Any](
          // tells JAX the number of steps, also when there are no values yet
          Jax.jnp.arange(1, extent.size),
          Steps.from(fixedAll, rest),
          Steps.from(targetData, rest)
        )
        val previousKnown = target match
          case Target.None        => firstUnknown.isEmpty
          case Target.Draw(_, _)  => false
          case Target.Score(_, _) => true

        val outRest =
          if previousKnown then
            // every site's values at the steps before; none for a site after
            // the target, for which any value will do: that of the first step
            val allButLast = py.Dynamic.global.slice(py.None, -1)
            val previous = stepSites.map: site =>
              if targetSite.contains(site) then Some(Steps.from(targetData, allButLast))
              else fixed.get(site).map(Steps.from(_, allButLast))
            val body = (x: Jax.PyDynamic) =>
              OnError.traceStack:
                runNext(
                  x,
                  i =>
                    if previous(i).isDefined then x.bracketAccess(3).bracketAccess(i)
                    else run0.values(stepSites(i)).as[py.Dynamic]
                )._2
            val previousAll = tuple(previous.map(p => p.getOrElse(py.None): py.Any).toPythonCopy)
            Jax.jax_helper.vmap(body, 0)(tuple((inputs :+ previousAll).toPythonCopy))
          else
            val body = (carry: Jax.PyDynamic, x: Jax.PyDynamic) =>
              OnError.traceStack:
                val (run, out) = runNext(x, i => carry.bracketAccess(i))
                tuple(Seq(tuple(stepSites.map(run.values).toPythonCopy), out).toPythonCopy)
            val carry0 = tuple(stepSites.map(run0.values).toPythonCopy)
            Jax.jax_helper.scan(body, carry0, tuple(inputs.toPythonCopy)).bracketAccess(1)

        if firstUnknown.map(_.site) != nextUnknown.map(_.site) then
          throw IllegalArgumentException(
            s"The first and the next steps of chain '${path.mkString(".")}' sample the sites in different orders: " +
              "sample them in the same order."
          )
        (Out(Steps.prepend(out0, outRest)), firstUnknown)

private object Steps:
  /** Entry `i` along the leading axis of every leaf of a pytree. */
  def at(tree: py.Any, i: Int): py.Dynamic = slicer(tree, i)

  /** The entries `rest`, a slice, along the leading axis of every leaf. */
  def from(tree: py.Any, rest: py.Any): py.Dynamic = slicer(tree, rest)

  /** A leading axis of length 1 added to every leaf. */
  def withAxis(tree: py.Any): py.Dynamic = mapper(tree)

  /** `head`, with a leading axis added, in front of `tail` along the leading
    * axis, leaf by leaf.
    */
  def prepend(head: py.Any, tail: py.Any): py.Dynamic = concat(head, tail)

  private lazy val slicer =
    py.eval("lambda t, i: __import__('jax').tree_util.tree_map(lambda a: a[i], t)")
  private lazy val mapper =
    py.eval("lambda t: __import__('jax').tree_util.tree_map(lambda a: a[None], t)")
  private lazy val concat = py.eval(
    "lambda h, t: __import__('jax').tree_util.tree_map(lambda a, b: __import__('jax').numpy.concatenate([a[None], b]), h, t)"
  )
