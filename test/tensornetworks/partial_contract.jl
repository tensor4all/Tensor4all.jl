using Test
using Tensor4all

const TN_PC = Tensor4all.TensorNetworks

function _pc_two_site_tt(; tags_prefix="a")
    s1 = Index(2; tags=[tags_prefix, "s=1"])
    s2 = Index(2; tags=[tags_prefix, "s=2"])
    link = Index(2; tags=[tags_prefix, "link"])
    tt = TN_PC.TensorTrain([
        Tensor([1.0 0.0; 0.0 1.0], [s1, link]),
        Tensor([1.0 3.0; 2.0 4.0], [link, s2]),
    ])
    return tt, [s1, s2]
end

@testset "TensorNetworks partial_contract" begin
    @testset "diagonal pairs compute elementwise product" begin
        a, a_sites = _pc_two_site_tt(tags_prefix="a")
        b, b_sites = _pc_two_site_tt(tags_prefix="b")
        spec = TN_PC.PartialContractionSpec(
            Pair{Index,Index}[],
            [a_sites[1] => b_sites[1], a_sites[2] => b_sites[2]];
            output_order=a_sites,
        )

        result = TN_PC.partial_contract(a, b, spec)
        dense_result = Array(TN_PC.to_dense(result), a_sites...)
        dense_a = Array(TN_PC.to_dense(a), a_sites...)
        dense_b = Array(TN_PC.to_dense(b), b_sites...)

        @test dense_result ≈ dense_a .* dense_b
        @test TN_PC.siteinds(result) == [[a_sites[1]], [a_sites[2]]]
    end

    @testset "elementwise_product is a thin convenience wrapper" begin
        a, a_sites = _pc_two_site_tt(tags_prefix="aew")
        b, b_sites = _pc_two_site_tt(tags_prefix="bew")

        result = TN_PC.elementwise_product(a, b)
        @test Array(TN_PC.to_dense(result), a_sites...) ≈
              Array(TN_PC.to_dense(a), a_sites...) .* Array(TN_PC.to_dense(b), b_sites...)
    end

    @testset "zipup truncation reaches canonical rank (#112)" begin
        # Tutorial 04 inputs: f(x) = x^2, g(x) = sin(10x) on [0, 1), R = 7.
        grid = Tensor4all.QuanticsGrids.DiscretizedGrid{1}(7, 0.0, 1.0; includeendpoint=false)
        qtt(fn) = first(Tensor4all.QuanticsTCI.quanticscrossinterpolate(
            Float64, fn, grid; tolerance=1e-12, maxbonddim=32, maxiter=200,
        ))
        function indexed(q; tag)
            simple = Tensor4all.SimpleTT.TensorTrain(q.tci)
            sites = [Index(2; tags=[tag, "bit=$i"]) for i in 1:length(simple)]
            return TN_PC.TensorTrain(simple, sites), sites
        end
        tt_f, _ = indexed(qtt(x -> x^2); tag="f112")
        tt_g, sites_g = indexed(qtt(x -> sin(10x)); tag="g112")
        @test TN_PC.linkdims(tt_f) == [2, 3, 3, 3, 3, 2]
        @test TN_PC.linkdims(tt_g) == [2, 2, 2, 2, 2, 2]

        threshold = 1e-12
        maxdim = 32
        canonical = [2, 4, 6, 6, 4, 2]
        unconstrained = TN_PC.elementwise_product(tt_f, tt_g)
        post = TN_PC.truncate(unconstrained; threshold, maxdim)
        @test TN_PC.linkdims(post) == canonical

        raw = TN_PC.elementwise_product(tt_f, tt_g; threshold, maxdim)
        @test TN_PC.linkdims(raw) == canonical
        @test TN_PC.linkdims(raw) == TN_PC.linkdims(post)
        sites_f = first.(TN_PC.siteinds(tt_f))
        @test Array(TN_PC.to_dense(raw), sites_f...) ≈ Array(TN_PC.to_dense(unconstrained), sites_f...) rtol = 1e-10

        spec = TN_PC.PartialContractionSpec(
            Pair{Index,Index}[],
            [l => r for (l, r) in zip(sites_f, sites_g)];
            output_order=sites_f,
        )
        pc = TN_PC.partial_contract(tt_f, tt_g, spec; threshold, maxdim)
        pc_post = TN_PC.truncate(TN_PC.partial_contract(tt_f, tt_g, spec); threshold, maxdim)
        @test TN_PC.linkdims(pc) == canonical
        @test TN_PC.linkdims(pc) == TN_PC.linkdims(pc_post)

        # maxdim-only request also gets the recompression sweep.
        raw_maxdim = TN_PC.elementwise_product(tt_f, tt_g; maxdim)
        post_maxdim = TN_PC.truncate(unconstrained; maxdim)
        @test TN_PC.linkdims(raw_maxdim) == TN_PC.linkdims(post_maxdim)

        # `svd_policy` alone is not a truncation request: no throw, no extra sweep,
        # same result as without the keyword (pre-#112 behaviour).
        policy = TN_PC.SvdTruncationPolicy()
        plain = TN_PC.partial_contract(tt_f, tt_g, spec)
        with_policy = TN_PC.partial_contract(tt_f, tt_g, spec; svd_policy=policy)
        @test TN_PC.linkdims(with_policy) == TN_PC.linkdims(plain)
        @test Array(TN_PC.to_dense(with_policy), sites_f...) ≈ Array(TN_PC.to_dense(plain), sites_f...) rtol = 1e-12
        @test TN_PC.linkdims(plain) == TN_PC.linkdims(unconstrained)
    end

    @testset "validation" begin
        a, a_sites = _pc_two_site_tt(tags_prefix="av")
        b, b_sites = _pc_two_site_tt(tags_prefix="bv")
        wrong_dim = Index(3; tags=["wrong"])
        missing = Index(2; tags=["missing"])

        @test_throws DimensionMismatch TN_PC.PartialContractionSpec(
            Pair{Index,Index}[],
            [a_sites[1] => wrong_dim],
        )
        @test_throws ArgumentError TN_PC.partial_contract(
            a,
            b,
            TN_PC.PartialContractionSpec(Pair{Index,Index}[], [missing => b_sites[1]]),
        )
        @test_throws ArgumentError TN_PC.PartialContractionSpec(
            Pair{Index,Index}[],
            [a_sites[1] => b_sites[1], a_sites[1] => b_sites[2]],
        )
    end
end
