package witdraw

import dimwit.*
import scala.collection.mutable

/** Runs `model` with the given sites fixed to observed values.
  *
  * {{{
  * ForwardSampler.run(key)(observe(Sigma := Tensor0(1f))(model(x)))
  *
  * ModelScorer.run:
  *   observe(Y := yData, Sigma := sigma):
  *     model(x)
  * }}}
  *
  * It is an error to observe a site twice, to observe a site the model never
  * samples, or to run a model that samples a site more than once.
  */
def observe[A](observations: Observation[?, ?]*)(model: ProbProg[A])(using
    ProbContext
): A =
  intercept("observed", "observe", observations.map(o => o.site -> o.value))(
    [T <: Tuple, V] =>
      (statement: SampleStatement[T, V], value: Tensor[?, ?]) =>
        if statement.value.isDefined then
          throw IllegalArgumentException(
            s"Site '${statement.site.name}' is observed twice, by nested observe blocks."
          )
        statement.copy(value = Some(value.asInstanceOf[Tensor[T, V]]))
  )(model)

/** Whether a handler outside fixes the value of `site`, e.g. observes it, so
  * that the site is not free: [[observe]] and the parameters of a [[witdraw.inference.Latent]]
  * fix values. A transformation that treats free sites differently asks it,
  * e.g. [[witdraw.marginal.marginalize]], which sums out only free sites. A handler of your
  * own that fixes values should answer it.
  */
final case class Fixed(site: SiteDef[?, ?]) extends Query[Boolean]:
  def default = false

/** Runs `model`, and changes the statement of each site in `sites` with
  * `change`, which fixes its value, e.g. to observe it, before passing it on:
  * to [[Fixed]], it answers yes for these sites. `what` and `handler`
  * name the change and the handler in errors: it is an error to give a site
  * twice, to give a site the model never samples, or to run a model that
  * samples a site more than once.
  */
private[witdraw] def intercept[A, X](
    what: String,
    handler: String,
    sites: Seq[(SiteDef[?, ?], X)]
)(
    change: [T <: Tuple, V] => (SampleStatement[T, V], X) => SampleStatement[T, V]
)(model: ProbProg[A])(using outer: ProbContext): A =
  for (site, xs) <- sites.groupBy(_._1) if xs.size > 1 do
    throw IllegalArgumentException(
      s"Site '${site.name}' is $what more than once in the same $handler."
    )
  val bySite: Map[SiteDef[?, ?], X] = sites.toMap
  val sampled = mutable.LinkedHashSet.empty[SiteDef[?, ?]]

  val result = model(using
    new Handler(outer):
      def sample[T <: Tuple, V](
          statement: SampleStatement[T, V]
      ): Tensor[T, V] =
        val site = statement.site
        if !sampled.add(site) then throw sampledTwice(site)
        bySite.get(site) match
          case None    => outer.sample(statement)
          case Some(x) => outer.sample(change[T, V](statement, x))

      override def ask[R](query: Query[R]): R = query match
        case Fixed(site) if bySite.contains(site) => true
        case _                                    => outer.ask(query)
  )

  for site <- bySite.keys if !sampled.contains(site) do
    val found =
      if sampled.isEmpty then
        // usually a model object passed without calling it: Scala accepts
        // `m` for a ProbProg, as a program that returns the object
        "The model samples no sites at all: was a model passed without " +
          "calling it, e.g. `m` instead of `m()` or `m(x)`?"
      else s"Sites in the model: ${sampled.map(_.name).mkString(", ")}."
    throw IllegalArgumentException(
      s"Site '${site.name}' is $what, but the model never samples it. $found"
    )
  result
