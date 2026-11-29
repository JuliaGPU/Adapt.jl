# predefined adaptors for working with types from the Julia standard library

# Recurse instead of calling `map`, whose NamedTuple method is not specialized
# on the mapped function
adapt_structure(to, xs::NamedTuple{names}) where {names} =
  NamedTuple{names}(adapt_structure(to, Tuple(xs)))
# Specialize on small Tuples. Avoid `map` for longer ones where possible, because Base's
# `map` over 32 or more elements is not inferable.
function adapt_structure(to, xs::Tuple)
  if length(xs) ≤ 20
    _adapt_tuple_structure(to, xs)
  elseif xs isa NTuple
    _adapt_homogeneous_tuple(to, xs)
  else
    _adapt_long_tuple(to, xs)
  end
end
_adapt_tuple_structure(to, xs::Tuple) =
  (adapt(to, first(xs)), _adapt_tuple_structure(to, Base.tail(xs))...)
_adapt_tuple_structure(to, xs::Tuple{}) = ()
_adapt_tuple_structure(to, xs::Tuple{<:Any}) = (adapt(to, first(xs)), )

# Unrolling costs compile time (about 0.5s for 1000 elements), so it is bounded. The bound
# is a compilation budget, not a size limit. The indices are literals, so every element's
# type is known directly: indexing from a closure (as `ntuple` does) relies on constant
# propagation, and when that doesn't happen inference sees all element types at once, which
# can take minutes to compile and loses the result type (#131).
@generated function _adapt_long_tuple(to, xs::Tuple)
  N = fieldcount(xs)
  N ≤ 1024 || return :(map(adapt(to), xs))
  entries = [:(adapt(to, getfield(xs, $i))) for i in 1:N]
  return :(($(entries...),))
end

# Homogeneous tuples (e.g. kernel arguments) are adapted in a loop instead, which is
# inferable without unrolling as long as the elements adapt to a single isbits type.
function _adapt_homogeneous_tuple(to, xs::NTuple{N}) where {N}
  y = adapt(to, xs[1])
  S = typeof(y)
  isbitstype(S) || return (y, _adapt_long_tuple(to, Base.tail(xs))...)
  r = Ref{NTuple{N,S}}()
  GC.@preserve r begin
    p = Ptr{S}(Base.unsafe_convert(Ptr{NTuple{N,S}}, r))
    unsafe_store!(p, y, 1)
    for i in 2:N
      z = adapt(to, xs[i])
      if !(z isa S)
        # the adapted type depends on the value; keep what was adapted already
        return (ntuple(j -> unsafe_load(p, j), i-1)..., z, map(adapt(to), xs[i+1:N])...)
      end
      unsafe_store!(p, z, i)
    end
  end
  r[]
end


## Closures

# two things can be captured: static parameters, and actual values (fields)

# The rule is generated so that the type bookkeeping happens when generating, not during
# inference: when this method recurses (a closure capturing a closure or a `ComposedFunction`),
# inference stops constant-folding the reflection and the result type is lost.
@generated function adapt_structure(to, f::F) where {F<:Function}
  # how many type parameters does this function have?
  # each captured value will have one (with the exception of boxed values)
  num_type_params = length(F.parameters)
  num_type_params <= 0 && return :f

  # the remainder of the parameters are static parameters
  num_typed_captures = count(!(==(Core.Box)), fieldtypes(F))
  num_static_params = num_type_params - num_typed_captures
  # quoted, since a static parameter can be a value that does not evaluate to itself
  static_params = map(QuoteNode, F.parameters[1:num_static_params])
  # TODO: we should adapt the static parameters too
  #       (but adapt currently only works with values)

  # adapt the captured values
  fields = [:(adapt(to, getfield(f, $i))) for i in 1:fieldcount(F)]
  # TODO: this assumes the typevars of the closure matches the sparams + fields.
  #       that may not always be true, and definitely isn't for arbitrary callable objects.
  typed_captures = [:(Core.Typeof($(Symbol(:field, i)))) for i in 1:fieldcount(F)
                    if fieldtype(F, i) !== Core.Box]

  # create a new function
  quote
    $((:($(Symbol(:field, i)) = $(fields[i])) for i in 1:fieldcount(F))...)
    ftyp = $(F.name.wrapper){$(static_params...), $(typed_captures...)}
    $(Expr(:new, :ftyp, (Symbol(:field, i) for i in 1:fieldcount(F))...))
  end
end

adapt_structure(to, x::Core.Box) = Core.Box(adapt(to, x.contents))

# we can't rewrite opaque closures
adapt_structure(to, oc::Core.OpaqueClosure) = oc

# `Fix1` and `Fix2` are functions too, but the closure rule above is not inferable when it
# recurses into them from a closure that captures one
adapt_structure(to, f::Base.Fix1) = Base.Fix1(adapt(to, f.f), adapt(to, f.x))
adapt_structure(to, f::Base.Fix2) = Base.Fix2(adapt(to, f.f), adapt(to, f.x))


## Orderings

# sorting kernels capture these in their comparators, together with the user's `lt` and `by`
adapt_structure(to, o::Base.Order.Lt) = Base.Order.Lt(adapt(to, o.lt))
adapt_structure(to, o::Base.Order.By) = Base.Order.By(adapt(to, o.by), adapt(to, o.order))
adapt_structure(to, o::Base.Order.ReverseOrdering) =
  Base.Order.ReverseOrdering(adapt(to, o.fwd))
adapt_structure(to, o::Base.Order.Perm) =
  Base.Order.Perm(adapt(to, o.order), adapt(to, o.data))


## Broadcast

import Base.Broadcast: Broadcasted, Extruded

adapt_structure(to, bc::Broadcasted{Style}) where Style =
  Broadcasted{Style}(adapt(to, bc.f), adapt(to, bc.args), bc.axes)

adapt_structure(to, ex::Extruded) =
    Extruded(adapt(to, ex.x), ex.keeps, ex.defaults)


## Ranges

adapt_structure(to, r::UnitRange) =
  UnitRange(adapt(to, r.start), adapt(to, r.stop))

adapt_structure(to, r::Base.OneTo) = Base.OneTo(adapt(to, r.stop))

adapt_structure(to, r::StepRange) =
  StepRange(adapt(to, r.start), adapt(to, r.step), adapt(to, r.stop))

adapt_structure(to, r::StepRangeLen{T}) where T =
  StepRangeLen{T}(adapt(to, r.ref), adapt(to, r.step), r.len, r.offset)

adapt_structure(to, r::Base.Slice) = Base.Slice(adapt(to, r.indices))

adapt_structure(to, r::LinRange) =
  LinRange(adapt(to, r.start), adapt(to, r.stop), r.len)

## CartesianIndices

adapt_structure(to, ci::CartesianIndices) = ci
