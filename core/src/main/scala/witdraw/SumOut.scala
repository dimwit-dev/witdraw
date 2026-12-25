package witdraw

import dimwit.*
import dimwit.jax.Jax
import dimwit.random.Random
import dimwit.stats.{Distribution, LogProb}
import dimwit.tensor.Labels
import dimwit.tensortree.TensorTree
import me.shadaj.scalapy.py
import me.shadaj.scalapy.py.SeqConverters
import scala.collection.mutable

/** The axis along the values of a site summed out. */
private[witdraw] trait Choice derives Label

/** Runs `block` with the discrete site `z` summed out, as a program
  * transformation: no interpreter needs to know. [[marginalize]] is the way
  * to ask for it; this is how it is done.
  *
  * `z` is never sent out. Every other site of the block is sent out once, as
  * an ordinary site, whose distribution is its distribution given the sites
  * of the block before it, with `z` summed out:
  * {{{
  * p(s | earlier) = sum_k w_k p(s | z = k, earlier),   w_k ∝ p(z = k) p(earlier | z = k)
  * }}}
  * By the chain rule, these distributions together are the marginal
  * distribution of the block's sites, `sum_k p(z = k, sites)`. So
  * `Latent`, `NUTS` and `ModelScorer` see the marginal model unchanged.
  *
  * The result is the block's result with `z` drawn from its posterior given
  * all other sites of the block, so that e.g. the samples of a chain hold
  * posterior draws of `z`, with the key the interpreter answers to
  * [[Randomness]]. An interpreter that does not draw, e.g. `ModelScorer`,
  * gets `z` at its most probable value.
  *
  * Inside a plate, the block is the code of one item, so `z` is summed out
  * per item.
  *
  * When a handler outside fixes `z`, e.g. observes it, the block runs as it
  * is, and `z` is sent out with its value.
  *
  * Not yet: supports that depend on `z`.
  */
private[witdraw] def sumOut[A](z: SiteDef[?, ?])(block: ProbProg[A])(using outer: ProbContext): A =
  SumOut(z, c => block(using c), outer).run()

/** `block`, which gets the context to run in, with `z` summed out. Every
  * context it gets is an [[ItemContext]], so that the code of an item can be
  * a block, see [[SumOut.inItem]].
  */
private final class SumOut[A](z: SiteDef[?, ?], block: ProbContext => A, outer: ProbContext)
    extends Vectorised[A](outer):

  /** The values of `z`, along a leading axis, as a pytree. */
  private var zValues: py.Dynamic = py.None.as[py.Dynamic]

  protected def entries: py.Dynamic = zValues
  protected def perEntry: Boolean = false
  protected def weighs: Boolean = true
  protected def code(entry: py.Dynamic)(using c: ItemContext): A = block(c)

  protected def own[T <: Tuple, V](statement: SampleStatement[T, V], zv: py.Dynamic): Option[Tensor[T, V]] =
    // that z is not observed inside, upToZ checked
    if statement.site != z then None
    else Some(TensorTree.tensor[T, V](using statement.site.labels).fromPyTree(zv))

  def run(): A =
    if outer.ask(Fixed(z)) then block(outer)
    else
      // the sites before z do not depend on it: they are sent out as they
      // are, and then z's values are read from its support, given them
      var support: Option[Support[?, ?]] = None
      while support.isEmpty do
        upToZ() match
          case Left(statement) =>
            val site = statement.site.asInstanceOf[SiteDef[Tuple, Any]]
            val v = outer.sample(statement.asInstanceOf[SampleStatement[Tuple, Any]])
            known(site) = TensorTree.tensor[Tuple, Any](using site.labels).toPyTree(v).as[py.Dynamic]
          case Right(s) => support = Some(s)
      zValues = valuesOf(support.get)
      val out = sendAll(resultTree = None)
      // the result: if the run draws, e.g. ForwardSampler and so
      // Latent.result, z drawn from its posterior given all sites; else, e.g.
      // when scoring, nothing is drawn, and z is its most probable value
      val index = outer.ask(Randomness(z)) match
        case Some(key) => Jax.jrandom.categorical(key.jaxKey, out.logWeights)
        case None      => Jax.jnp.argmax(out.logWeights)
      runOnce(zValues.bracketAccess(index))

  /** Sends the site out with its distribution given the sites before it, a
    * mixture over the values of `z`, see [[mixture]].
    */
  protected def send(u: Unknown, out: Out): Unit =
    val site = u.site.asInstanceOf[SiteDef[Tuple, Any]]
    val tree = TensorTree.tensor[Tuple, Any](using site.labels)
    // what all values of z agree on: take the first
    val value =
      if u.observed then Some(tree.fromPyTree(Vectorised.first(out.observed)))
      else None
    val support = supportFrom(u.support.asInstanceOf[Support[Tuple, Any]], Vectorised.first(out.bounds), tree)
    val v = outer.sample(SampleStatement(site, mixture(site, known.toMap), support, value))
    known(u.site) = tree.toPyTree(v).as[py.Dynamic]

  /** The distribution of `site` given the sites in `before`, with `z` summed
    * out: a mixture of its distributions for the values of `z`, weighted by
    * how well each value explains the sites before it.
    */
  private def mixture[T <: Tuple, V](
      site: SiteDef[T, V],
      before: Map[SiteDef[?, ?], py.Dynamic]
  ): Distribution[T, V] =
    given Labels[T] = site.labels
    val tree = TensorTree.tensor[T, V]
    new Distribution[T, V]:
      def sample(k: Random.Key): Tensor[T, V] =
        val (kBranch, kDraw) = k.split2()
        val (out, _) = runEntries(before, Target.Draw(site, kDraw.jaxKey))
        val branch = Jax.jrandom.categorical(kBranch.jaxKey, out.logWeights)
        tree.fromPyTree(out.target.bracketAccess(branch))

      def logProb(x: Tensor[T, V]): Tensor0[LogProb] =
        val (out, _) = runEntries(before, Target.Score(site, tree.toPyTree(x).as[py.Dynamic]))
        val logW = out.logWeights
        val lse = Jax.jax.scipy.special.logsumexp
        val l = lse(logW + out.target) - lse(logW)
        LogProb(TensorTree.tensor[EmptyTuple, Float32].fromPyTree(l))

  /** The block once, with `z` and every other site set. */
  private def runOnce(zv: py.Dynamic): A =
    val sampled = mutable.Set.empty[SiteDef[?, ?]]
    block(
      new Handler(outer) with ItemContext:
        def sample[T <: Tuple, V](statement: SampleStatement[T, V]): Tensor[T, V] =
          val site = statement.site
          if !sampled.add(site) then throw sampledTwice(site)
          val tree = TensorTree.tensor[T, V](using site.labels)
          if site == z then tree.fromPyTree(zv)
          else tree.fromPyTree(known(site))
    )

  /** The block, with the sites sent out so far set to their values, run up
    * to `z`: the statement of the first site before `z` without a value, or
    * else the support of `z`. Sends nothing out.
    */
  private def upToZ(): Either[SampleStatement[?, ?], Support[?, ?]] =
    var found: Option[Either[SampleStatement[?, ?], Support[?, ?]]] = None
    val sampled = mutable.Set.empty[SiteDef[?, ?]]
    // under jit, every computation is traced, also of fixed numbers such as
    // the bounds of a DiscreteUniform(0, 3): in this run, computations that
    // depend on no traced value are done at once, so such bounds are numbers
    SumOut.atCompileTime:
      block(
        new Handler(outer) with ItemContext:
          def sample[T <: Tuple, V](statement: SampleStatement[T, V]): Tensor[T, V] =
            val site = statement.site
            if !sampled.add(site) then throw sampledTwice(site)
            val tree = TensorTree.tensor[T, V](using site.labels)
            val v = known.get(site) match
              case Some(k) => tree.fromPyTree(k)
              case None    => statement.value.getOrElse(statement.distribution.sample(Random.Key(0)))
            if found.isEmpty then
              if site == z then
                if statement.value.isDefined then throw observedInside(z)
                if v.shape.dimensions.nonEmpty then
                  throw IllegalArgumentException(
                    s"Site '${z.name}' is summed out, but it is not scalar (shape ${v.shape}). Only scalar sites " +
                      "can be summed out; for one value per item, declare the site in a plate."
                  )
                found = Some(Right(statement.support))
              else if !known.contains(site) then found = Some(Left(statement))
            v
      )
    found.getOrElse(
      throw IllegalArgumentException(s"Site '${z.name}' is summed out, but the block never samples it.")
    )

  /** The values of `z`, from its support, along a leading axis, as a pytree. */
  private def valuesOf(support: Support[?, ?]): py.Dynamic =
    def values[V](t: Tensor1[Choice, V]) = TensorTree.tensor[Tuple1[Choice], V].toPyTree(t).as[py.Dynamic]
    // the support was computed at compile time, see upToZ: fixed bounds are
    // numbers, and bounds computed from other sites are traced
    val listed: Either[Array[Int], Unit] = support match
      case Support.Integers(lo, hi) =>
        try Left(Array.range(lo.asInstanceOf[Tensor0[Int32]].item, hi.asInstanceOf[Tensor0[Int32]].item))
        catch
          case e: Exception =>
            throw IllegalArgumentException(
              s"Site '${z.name}' is summed out, but its values depend on other sites: the bounds of its values " +
                "must be fixed numbers."
            )
      case Support.Booleans() => Right(())
      case other =>
        throw IllegalArgumentException(
          s"Site '${z.name}' is summed out, but its values cannot be listed (support $other)."
        )
    listed match
      case Left(ints) => values(Tensor1(Axis[Choice]).fromArray(ints))
      case Right(_)   => values(Tensor1(Axis[Choice]).fromArray(Array(false, true)))

  private def observedInside(site: SiteDef[?, ?]) =
    IllegalArgumentException(
      s"Site '${site.name}' is marginalized, but its value is fixed inside the marginalize block, e.g. it is " +
        "observed there. Only latent sites can be summed out; to fix its value, observe it outside the block."
    )

  /** The support of a site sent out, from its support for a value of `z`
    * and its bounds for the first value. Supports without bounds are kept as
    * they are; other ones are unknown.
    */
  private def supportFrom[T <: Tuple, V](
      support: Support[T, V],
      bounds: py.Dynamic,
      tree: TensorTree[Tensor[T, V]]
  ): Support[T, V] =
    Vectorised.withBounds(support, bounds, tree).getOrElse:
      support match
        case s @ (Support.Simplex() | Support.Ordered() | Support.CorrelationMatrix()) => s
        case _                                                                        => Support.Unknown()

private[witdraw] object SumOut:
  /** The code of an item, with `z` summed out in it. */
  def inItem[A](z: SiteDef[?, ?])(body: ItemContext ?=> A): ItemContext ?=> A =
    // the contexts of SumOut are ItemContexts
    SumOut(z, c => body(using c.asInstanceOf[ItemContext]), summon[ItemContext]).run()

  /** `body`, with computations that depend on no traced value done at once,
    * also under jit: JAX's `ensure_compile_time_eval`.
    */
  def atCompileTime[A](body: => A): A =
    val context = Jax.jax.ensure_compile_time_eval()
    context.__enter__()
    try body
    finally context.__exit__(py.None, py.None, py.None)
