#include <NoxML/NoxML.h>
#include <NoxML/NoxML_C.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <thread>
#include <vector>

namespace
{
    int g_failures = 0;

    void Check(bool cond, const char* expr, int line)
    {
        if (!cond)
        {
            std::fprintf(stderr, "[FAIL] line %d: %s\n", line, expr);
            ++g_failures;
        }
    }

    bool Near(float a, float b, float eps = 1e-4f)
    {
        return std::fabs(a - b) <= eps;
    }

#define NOX_EXPECT(expr) Check((expr), #expr, __LINE__)

    void TestSchemasAndHashing()
    {
        NoxML::ObservationSchema obsA;
        obsA.AddVec3("pos", 0.01f)
            .AddVec3("vel", 0.1f)
            .AddOneHot("state", 4)
            .AddVariableSet("enemies", 5, NoxML::ObsNode{ .name = "enemy", .kind = NoxML::ObsNodeKind::Float, .count = 4 });
        // 3 + 3 + 4 + 5 * (4 + 1) = 35
        NOX_EXPECT(obsA.TotalFloatCount() == 35);

        NoxML::ObservationSchema obsB;
        obsB.AddVec3("pos", 0.01f)
            .AddVec3("vel", 0.1f)
            .AddOneHot("state", 4)
            .AddVariableSet("enemies", 5, NoxML::ObsNode{ .name = "enemy", .kind = NoxML::ObsNodeKind::Float, .count = 4 });
        NOX_EXPECT(obsA.ComputeHash() == obsB.ComputeHash());

        // Changing observation structure must change the schema hash.
        obsB.AddFloat("extra", 1);
        NOX_EXPECT(obsA.ComputeHash() != obsB.ComputeHash());

        NoxML::ActionSchema act;
        act.AddContinuous("move", 2, -1.0f, 1.0f)
           .AddDiscrete("attack", 3)
           .AddDiscrete("jump", 2);
        NOX_EXPECT(act.ContinuousCount() == 2);
        NOX_EXPECT(act.DiscreteBranchCount() == 2);
        NOX_EXPECT(act.TotalActionMaskSize() == 5);
    }

    void TestSensorsAndActionMasks()
    {
        // ObservationStack: 2 floats x 3 frames
        NoxML::ObservationStack stack(2, 3);
        const float f0[2] = { 1.0f, 2.0f };
        const float f1[2] = { 3.0f, 4.0f };
        const float f2[2] = { 5.0f, 6.0f };
        stack.Push(f0);
        // First push replicates across all slots
        NOX_EXPECT(Near(stack.View()[0], 1.0f) && Near(stack.View()[4], 1.0f) && Near(stack.View()[5], 2.0f));
        stack.Push(f1);
        stack.Push(f2);
        // Expected: [f0, f1, f2]
        NOX_EXPECT(Near(stack.View()[0], 1.0f) && Near(stack.View()[1], 2.0f));
        NOX_EXPECT(Near(stack.View()[2], 3.0f) && Near(stack.View()[3], 4.0f));
        NOX_EXPECT(Near(stack.View()[4], 5.0f) && Near(stack.View()[5], 6.0f));

        // BufferSensor: max 3 elements of 2 floats -> 3*2 + 3 = 9 floats
        NoxML::BufferSensor buf(3, 2);
        const float e0[2] = { 10.0f, 20.0f };
        NOX_EXPECT(buf.Append(e0));
        NOX_EXPECT(buf.Count() == 1);
        std::vector<float> flat(buf.TotalFloats(), -1.0f);
        NoxML::ObservationWriter writer(flat.data(), static_cast<uint32_t>(flat.size()));
        buf.WriteTo(writer);
        NOX_EXPECT(!writer.Overflowed() && writer.Written() == 9);
        NOX_EXPECT(Near(flat[0], 10.0f) && Near(flat[1], 20.0f));
        NOX_EXPECT(Near(flat[6], 1.0f) && Near(flat[7], 0.0f) && Near(flat[8], 0.0f));

        // RayPerceptionEncoder: 2 rays, 3 tags -> 2 * (2 + 3) = 10 floats
        NoxML::RayHit hits[2] = {
            { true, 0.25f, 1u },
            { false, 0.0f, 0u }
        };
        std::vector<float> rayFlat(NoxML::RayPerceptionEncoder::TotalFloats(2, 3), -1.0f);
        NoxML::ObservationWriter rw(rayFlat.data(), static_cast<uint32_t>(rayFlat.size()));
        NoxML::RayPerceptionEncoder::Encode(hits, 3, rw);
        NOX_EXPECT(Near(rayFlat[0], 1.0f) && Near(rayFlat[1], 0.25f) && Near(rayFlat[3], 1.0f));
        NOX_EXPECT(Near(rayFlat[5], 0.0f) && Near(rayFlat[6], 1.0f) && Near(rayFlat[7], 0.0f));

        // ActionMaskWriter
        NoxML::ActionSchema act;
        act.AddDiscrete("b0", 3).AddDiscrete("b1", 2);
        NoxML::ActionBuffer ab;
        ab.Configure(act);
        NoxML::ActionMaskWriter mw(ab);
        mw.SetActionEnabled(0, 1, false);
        mw.DisableAllExcept(1, 1);
        NOX_EXPECT(ab.discreteMask[0] == 1 && ab.discreteMask[1] == 0 && ab.discreteMask[2] == 1);
        NOX_EXPECT(ab.discreteMask[3] == 0 && ab.discreteMask[4] == 1);
    }

    void TestMlpObsNormMaskAndSerialization()
    {
        NoxML::ModelSpec spec{};
        spec.schemaHash          = 0x123456789ABCDEF0ull;
        spec.inputDim            = 4;
        spec.continuousOutputDim = 1;
        spec.discreteBranchSizes = { 3 };

        spec.obsNorm.enabled = true;
        spec.obsNorm.clip    = 5.0f;
        spec.obsNorm.mean    = { 1.0f, 2.0f, 3.0f, 4.0f };
        spec.obsNorm.invStd  = { 0.5f, 0.5f, 0.5f, 0.5f };

        // Layer 0: Linear(4 -> 4) + ReLU (identity weights)
        NoxML::LayerDesc l0{};
        l0.kind       = NoxML::LayerKind::Linear;
        l0.activation = NoxML::ActivationType::ReLU;
        l0.inDim      = 4;
        l0.outDim     = 4;
        l0.weights    = {
            1, 0, 0, 0,
            0, 1, 0, 0,
            0, 0, 1, 0,
            0, 0, 0, 1,
        };
        l0.bias = { 0, 0, 0, 0 };
        spec.layers.push_back(l0);

        // Layer 1: Linear(4 -> 4) (1 continuous + 3 discrete logits)
        NoxML::LayerDesc l1{};
        l1.kind       = NoxML::LayerKind::Linear;
        l1.activation = NoxML::ActivationType::None;
        l1.inDim      = 4;
        l1.outDim     = 4;
        l1.weights    = {
            1, 1, 0, 0, // continuous = x0 + x1
            0, 0, 1, 0, // logit 0 = x2
            0, 0, 0, 2, // logit 1 = 2*x3 (highest)
            1, 0, 0, 0, // logit 2 = x0
        };
        l1.bias = { 0.5f, 0.0f, 0.0f, 0.0f };
        spec.layers.push_back(l1);

        // Binary round-trip + schema hash check
        std::vector<uint8_t> bytes;
        NOX_EXPECT(NoxML::NativeSimdBackend::SaveToBytes(spec, bytes).ok);

        NoxML::ModelSpec badSpec{};
        NOX_EXPECT(!NoxML::NativeSimdBackend::LoadFromBytes(bytes, badSpec, 0xDEADBEEFull).ok);

        NoxML::ModelSpec loaded{};
        NOX_EXPECT(NoxML::NativeSimdBackend::LoadFromBytes(bytes, loaded, spec.schemaHash).ok);

        NoxML::NativeSimdBackend backend(loaded);

        // Batch of 2 agents
        // Agent 0 obs: [3, 0, 5, 8] -> normed: [1, -1, 1, 2] -> ReLU: [1, 0, 1, 2]
        //   cont = 1 + 0 + 0.5 = 1.5; logits = [1, 4, 1] -> unmasked argmax = 1, masked(disable 1) = 0
        // Agent 1 obs: [5, 6, 3, 4] -> normed: [2, 2, 0, 0] -> ReLU: [2, 2, 0, 0]
        //   cont = 2 + 2 + 0.5 = 4.5; logits = [0, 0, 2] -> argmax = 2
        const float obs[8]      = { 3, 0, 5, 8,  5, 6, 3, 4 };
        const uint8_t mask[6]   = { 1, 0, 1,     1, 1, 1 };
        float outCont[2]        = {};
        int32_t outDisc[2]      = { -1, -1 };

        NoxML::EvalBatchRequest req{};
        req.batchSize     = 2;
        req.observations  = obs;
        req.actionMask    = mask;
        req.outContinuous = outCont;
        req.outDiscrete   = outDisc;
        NOX_EXPECT(backend.EvaluateBatch(req).ok);

        NOX_EXPECT(Near(outCont[0], 1.5f));
        NOX_EXPECT(outDisc[0] == 0); // action 1 was masked out!
        NOX_EXPECT(Near(outCont[1], 4.5f));
        NOX_EXPECT(outDisc[1] == 2);
    }

    void TestGruAndLstmRecurrentMemory()
    {
        // Simple 1-unit GRU test: verify hidden state evolves across steps and matches PyTorch formula.
        NoxML::ModelSpec gruSpec{};
        gruSpec.inputDim            = 1;
        gruSpec.continuousOutputDim = 1;
        gruSpec.memoryType          = NoxML::MemoryType::GRU;
        gruSpec.memoryLayers        = 1;
        gruSpec.memoryHiddenSize    = 1;

        NoxML::LayerDesc gru{};
        gru.kind    = NoxML::LayerKind::GRU;
        gru.inDim   = 1;
        gru.outDim  = 1;
        // W_ih = [0, 0, 1], W_hh = [0, 0, 0.5]
        gru.weights = { 0.0f, 0.0f, 1.0f,  0.0f, 0.0f, 0.5f };
        gru.bias    = { 0.0f, 0.0f, 0.0f,  0.0f, 0.0f, 0.0f };
        gruSpec.layers.push_back(gru);

        NoxML::NativeSimdBackend gruBackend(gruSpec);
        NoxML::MemoryState mem;
        mem.Configure(NoxML::MemoryType::GRU, 1, 1);

        const float x = 1.0f;
        float y       = 0.0f;
        NoxML::EvalBatchRequest req{};
        req.batchSize     = 1;
        req.observations  = &x;
        req.memoryState   = mem.data.data();
        req.outContinuous = &y;

        // Step 0: h=0 -> r=0.5, z=0.5, n=tanh(1.0) -> h1 = 0.5 * tanh(1.0)
        NOX_EXPECT(gruBackend.EvaluateBatch(req).ok);
        const float expectedH1 = 0.5f * std::tanh(1.0f);
        NOX_EXPECT(Near(y, expectedH1));
        NOX_EXPECT(Near(mem.data[0], expectedH1));

        // Step 1: h=h1 -> r=0.5, z=0.5, n=tanh(1.0 + 0.5 * 0.5 * h1) -> h2 = 0.5*n + 0.5*h1
        NOX_EXPECT(gruBackend.EvaluateBatch(req).ok);
        const float expectedN2 = std::tanh(1.0f + 0.25f * expectedH1);
        const float expectedH2 = 0.5f * expectedN2 + 0.5f * expectedH1;
        NOX_EXPECT(Near(y, expectedH2));

        // LSTM test: 1-unit LSTM with zero weights/biases -> i=f=o=0.5, g=0 -> h=0, c=0; with bias_i=0, bias_g=1 -> c=0.5*tanh(1)
        NoxML::ModelSpec lstmSpec{};
        lstmSpec.inputDim            = 1;
        lstmSpec.continuousOutputDim = 1;
        lstmSpec.memoryType          = NoxML::MemoryType::LSTM;
        lstmSpec.memoryLayers        = 1;
        lstmSpec.memoryHiddenSize    = 1;

        NoxML::LayerDesc lstm{};
        lstm.kind    = NoxML::LayerKind::LSTM;
        lstm.inDim   = 1;
        lstm.outDim  = 1;
        lstm.weights.assign(8, 0.0f);
        lstm.bias    = { 0, 0, 1.0f, 0,  0, 0, 0, 0 }; // b_ig = 1.0
        lstmSpec.layers.push_back(lstm);

        NoxML::NativeSimdBackend lstmBackend(lstmSpec);
        NoxML::MemoryState lstmMem;
        lstmMem.Configure(NoxML::MemoryType::LSTM, 1, 1);
        req.memoryState = lstmMem.data.data();
        NOX_EXPECT(lstmBackend.EvaluateBatch(req).ok);
        const float expectedC = 0.5f * std::tanh(1.0f);
        const float expectedH = 0.5f * std::tanh(expectedC);
        NOX_EXPECT(Near(y, expectedH));
        NOX_EXPECT(Near(lstmMem.data[1], expectedC));
    }

    void TestMultiHeadAttentionMaskedPool()
    {
        // VariableSet: S=3 elements of D=2, only first 2 valid (mask = [1, 1, 0])
        // Identity W_q, W_k, W_v, W_o -> masked mean pool of [2, 0] and [0, 2]
        NoxML::ModelSpec spec{};
        spec.inputDim            = 3 * (2 + 1); // 9
        spec.continuousOutputDim = 2;

        NoxML::LayerDesc attn{};
        attn.kind      = NoxML::LayerKind::MultiHeadAttention;
        attn.inDim     = 9;
        attn.outDim    = 2;
        attn.numHeads  = 1;
        attn.maxSeqLen = 3;
        // 4 identity 2x2 matrices: W_q, W_k, W_v, W_o
        for (int m = 0; m < 4; ++m)
        {
            attn.weights.push_back(1.0f); attn.weights.push_back(0.0f);
            attn.weights.push_back(0.0f); attn.weights.push_back(1.0f);
        }
        spec.layers.push_back(attn);

        NoxML::NativeSimdBackend backend(spec);
        // Token 0 = [2, 0], Token 1 = [0, 2], Token 2 = [999, 999] (masked out!)
        const float obs[9] = { 2, 0,  0, 2,  999, 999,   1, 1, 0 };
        float out[2]       = {};
        NoxML::EvalBatchRequest req{};
        req.batchSize     = 1;
        req.observations  = obs;
        req.outContinuous = out;
        NOX_EXPECT(backend.EvaluateBatch(req).ok);
        // Symmetric tokens [2,0] and [0,2] produce symmetric pooled output [1, 1] regardless of huge masked token 2!
        NOX_EXPECT(Near(out[0], 1.0f) && Near(out[1], 1.0f));
    }

    void TestEnvironmentManagerAndStaggeredDecisions()
    {
        NoxML::EnvironmentManager env;
        env.Params().SetFloat("difficulty", 0.75f);
        NOX_EXPECT(Near(env.Params().GetFloat("difficulty"), 0.75f));

        NoxML::BehaviorSpec beh;
        beh.name = "TestBeh";
        beh.observations.AddFloat("x", 2);
        beh.actions.AddContinuous("y", 1, -1.0f, 1.0f);

        // Simple identity-sum linear model: y = x0 + x1
        NoxML::ModelSpec spec{};
        spec.schemaHash          = beh.ComputeHash();
        spec.inputDim            = 2;
        spec.continuousOutputDim = 1;
        NoxML::LayerDesc l{};
        l.kind    = NoxML::LayerKind::Linear;
        l.inDim   = 2;
        l.outDim  = 1;
        l.weights = { 1.0f, 1.0f };
        l.bias    = { 0.0f };
        spec.layers.push_back(l);
        beh.inferenceBackend = std::make_shared<NoxML::NativeSimdBackend>(spec);

        const NoxML::BehaviorId bid = env.RegisterBehavior(std::move(beh));
        const NoxML::GroupId gid    = env.CreateGroup(bid);

        NoxML::AgentConfig cfg{};
        cfg.behaviorId     = bid;
        cfg.groupId        = gid;
        cfg.controlMode    = NoxML::ControlMode::Inference;
        cfg.decisionPeriod = 2; // Staggered: agent 0 on even steps, agent 1 on odd steps
        cfg.maxSteps       = 3;

        const NoxML::AgentId a0 = env.RegisterAgent(cfg);
        const NoxML::AgentId a1 = env.RegisterAgent(cfg);

        int resets = 0;
        env.SetResetCallback([&](NoxML::AgentId, uint64_t) { ++resets; });

        // Step 0: agent 0 decides, agent 1 keeps initial 0
        auto w0 = env.BeginObservation(a0); w0.WriteVec2(2.0f, 3.0f); env.EndObservation(a0);
        auto w1 = env.BeginObservation(a1); w1.WriteVec2(4.0f, 5.0f); env.EndObservation(a1);
        NOX_EXPECT(env.NeedsDecisionThisStep(a0));
        NOX_EXPECT(!env.NeedsDecisionThisStep(a1));
        NOX_EXPECT(env.Step().ok);
        NOX_EXPECT(Near(env.GetActionReader(a0).ReadContinuous(0), 5.0f));
        NOX_EXPECT(Near(env.GetActionReader(a1).ReadContinuous(0), 0.0f));

        // Step 1: agent 1 decides, agent 0 keeps cached 5.0
        auto w0b = env.BeginObservation(a0); w0b.WriteVec2(10.0f, 10.0f); env.EndObservation(a0);
        auto w1b = env.BeginObservation(a1); w1b.WriteVec2(4.0f, 5.0f); env.EndObservation(a1);
        NOX_EXPECT(!env.NeedsDecisionThisStep(a0));
        NOX_EXPECT(env.NeedsDecisionThisStep(a1));
        NOX_EXPECT(env.Step().ok);
        NOX_EXPECT(Near(env.GetActionReader(a0).ReadContinuous(0), 5.0f));
        NOX_EXPECT(Near(env.GetActionReader(a1).ReadContinuous(0), 9.0f));

        // Step 2 & 3: maxSteps=3 triggers auto-truncation & reset
        NOX_EXPECT(env.Step().ok);
        NOX_EXPECT(env.Step().ok);
        NOX_EXPECT(resets >= 2);
    }

    void TestTcpAndSharedMemLoopback()
    {
        // 1. TCP Loopback
        const uint16_t port = 15432;
        NoxML::TcpTransport server, client;
        std::vector<uint8_t> serverRx;
        NoxML::Result serverRes = NoxML::Result::Ok();

        std::thread serverThread([&]() {
            serverRes = server.ListenAndAccept("127.0.0.1", port);
            if (!serverRes) return;
            serverRes = server.Receive(serverRx);
            if (!serverRes) return;
            const std::vector<uint8_t> reply = { 9, 8, 7, 6 };
            serverRes = server.Send(reply);
        });

        // Give listener a brief moment and connect
        NoxML::Result connRes = NoxML::Result::Fail("not tried");
        for (int attempt = 0; attempt < 20; ++attempt)
        {
            connRes = client.Connect("127.0.0.1", port);
            if (connRes) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        NOX_EXPECT(connRes.ok);
        const std::vector<uint8_t> msg = { 1, 2, 3, 4, 5 };
        NOX_EXPECT(client.Send(msg).ok);
        std::vector<uint8_t> clientRx;
        NOX_EXPECT(client.Receive(clientRx).ok);
        serverThread.join();
        NOX_EXPECT(serverRes.ok);
        NOX_EXPECT(serverRx == msg);
        NOX_EXPECT(clientRx.size() == 4 && clientRx[0] == 9 && clientRx[3] == 6);

#ifdef _WIN32
        // 2. Shared Memory Loopback
        NoxML::SharedMemTransport shmHost, shmClient;
        NOX_EXPECT(shmHost.CreateHost("NoxMLTestLoopback", 65536).ok);
        NOX_EXPECT(shmClient.OpenClient("NoxMLTestLoopback", 65536).ok);
        const std::vector<uint8_t> shmPing = { 42, 43, 44 };
        NOX_EXPECT(shmHost.Send(shmPing).ok);
        std::vector<uint8_t> shmGot;
        NOX_EXPECT(shmClient.Receive(shmGot).ok);
        NOX_EXPECT(shmGot == shmPing);
        const std::vector<uint8_t> shmPong = { 99, 100 };
        NOX_EXPECT(shmClient.Send(shmPong).ok);
        std::vector<uint8_t> shmBack;
        NOX_EXPECT(shmHost.Receive(shmBack).ok);
        NOX_EXPECT(shmBack == shmPong);
#endif
    }

    // Without the bridge the classes still link, and say that they do nothing.
    void TestWithoutTraining()
    {
        auto tcp = std::make_unique<NoxML::TcpTransport>();
        const NoxML::Result listening = tcp->StartListening("127.0.0.1", 0);
        NOX_EXPECT(!listening.ok && !listening.error.empty());
        NOX_EXPECT(!tcp->IsListening() && !tcp->TryAccept() && !tcp->IsConnected());
        NoxML::SharedMemTransport shared;
        NOX_EXPECT(!shared.CreateHost("NoxMLWithoutTraining").ok && !shared.IsConnected());
        NoxML::TrainingBridge bridge(std::move(tcp));
        NoxML::EnvironmentManager env;
        NOX_EXPECT(!bridge.Handshake(env).ok && !bridge.IsConnected());
        bridge.Close();
    }

    void TestDemoRecorderRoundTrip()
    {
        NoxML::BehaviorSpec beh;
        beh.name = "DemoBeh";
        beh.observations.AddFloat("obs", 3);
        beh.actions.AddContinuous("steer", 1).AddDiscrete("boost", 2);

        NoxML::DemoRecorder rec;
        rec.BeginRecording(beh);
        const float o0[3]    = { 1.0f, 2.0f, 3.0f };
        const float c0[1]    = { 0.5f };
        const int32_t d0[1]  = { 1 };
        const uint8_t m0[2]  = { 1, 1 };
        rec.RecordStep(o0, c0, d0, m0, 1.0f, NoxML::EpisodeEndReason::None);
        rec.RecordStep(o0, c0, d0, m0, 2.0f, NoxML::EpisodeEndReason::Terminated);
        NOX_EXPECT(rec.CompletedEpisodeCount() == 1);
        NOX_EXPECT(rec.TotalRecordedSteps() == 2);

        std::vector<uint8_t> bytes;
        NOX_EXPECT(rec.SaveToBytes(bytes).ok);

        NoxML::DemoHeader hdr;
        std::vector<NoxML::DemoEpisode> eps;
        NOX_EXPECT(!NoxML::DemoReader::LoadFromBytes(bytes, hdr, eps, 0xBADull).ok);
        NOX_EXPECT(NoxML::DemoReader::LoadFromBytes(bytes, hdr, eps, beh.ComputeHash()).ok);
        NOX_EXPECT(hdr.behaviorName == "DemoBeh" && hdr.obsDim == 3 && hdr.continuousDim == 1);
        NOX_EXPECT(eps.size() == 1 && eps[0].steps.size() == 2);
        NOX_EXPECT(Near(eps[0].totalReward, 3.0f));
        NOX_EXPECT(eps[0].steps[1].endReason == NoxML::EpisodeEndReason::Terminated);
    }

    void TestCInterfaceEndToEnd()
    {
        NoxMLEnv env = noxmlCreateEnv();
        NOX_EXPECT(env != nullptr);

        const uint32_t discBranches[1] = { 2 };
        NoxMLBehaviorDesc bdesc{};
        bdesc.name                  = "CBeh";
        bdesc.obsFloatCount         = 2;
        bdesc.continuousActionCount = 1;
        bdesc.discreteBranchSizes   = discBranches;
        bdesc.discreteBranchCount   = 1;
        bdesc.stackFrames           = 1;
        const uint32_t bid          = noxmlRegisterBehavior(env, &bdesc);
        const uint64_t hash         = noxmlGetBehaviorSchemaHash(env, bid);
        NOX_EXPECT(hash != 0);

        // Save a tiny .nml model matching this behavior and load it through C ABI
        NoxML::ModelSpec spec{};
        spec.schemaHash          = hash;
        spec.inputDim            = 2;
        spec.continuousOutputDim = 1;
        spec.discreteBranchSizes = { 2 };
        NoxML::LayerDesc l{};
        l.kind    = NoxML::LayerKind::Linear;
        l.inDim   = 2;
        l.outDim  = 3;
        l.weights = { 1, 1,  1, 0,  0, 5 }; // cont = x0+x1, logit0 = x0, logit1 = 5*x1
        l.bias    = { 0, 0, 0 };
        spec.layers.push_back(l);

        const auto tmpModel = std::filesystem::temp_directory_path() / "noxml_capi_test.nml";
        const auto tmpRec   = std::filesystem::temp_directory_path() / "noxml_capi_test.nrec";
        NOX_EXPECT(NoxML::NativeSimdBackend::SaveToFile(spec, tmpModel).ok);

        NoxMLModel model = noxmlLoadModelFile(tmpModel.string().c_str(), hash);
        NOX_EXPECT(model != nullptr);
        NOX_EXPECT(noxmlAttachModelToBehavior(env, bid, model) == 1);

        NoxMLAgentDesc adesc{};
        adesc.behaviorId     = bid;
        adesc.groupId        = ~0u;
        adesc.mode           = NOXML_MODE_INFERENCE;
        adesc.decisionPeriod = 1;
        const uint32_t aid   = noxmlRegisterAgent(env, &adesc);

        const float obs[2] = { 2.0f, 3.0f };
        NOX_EXPECT(noxmlSetAgentObservation(env, aid, obs, 2) == 1);
        NOX_EXPECT(noxmlStep(env, nullptr) == 1);
        NOX_EXPECT(Near(noxmlReadContinuousAction(env, aid, 0), 5.0f));
        NOX_EXPECT(noxmlReadDiscreteAction(env, aid, 0) == 1);

        NoxMLRecorder rec = noxmlCreateRecorder(env, bid);
        NOX_EXPECT(rec != nullptr);
        noxmlRecorderPushAgentStep(rec, env, aid, 1.0f, NOXML_END_TERMINATED);
        NOX_EXPECT(noxmlRecorderSaveFile(rec, tmpRec.string().c_str()) == 1);

        noxmlDestroyRecorder(rec);
        noxmlDestroyModel(model);
        noxmlDestroyEnv(env);
        std::error_code ec;
        std::filesystem::remove(tmpModel, ec);
        std::filesystem::remove(tmpRec, ec);
    }

    void TestConv2DLayer()
    {
        // 1x3x3 input, 1x1x2x2 all-ones kernel, stride=1, pad=0 -> 1x2x2 sum-pooled output
        NoxML::ModelSpec spec{};
        spec.inputDim            = 9;
        spec.continuousOutputDim = 4;
        NoxML::LayerDesc conv{};
        conv.kind       = NoxML::LayerKind::Conv2D;
        conv.activation = NoxML::ActivationType::ReLU;
        conv.inDim      = 1;
        conv.outDim     = 1;
        conv.numHeads   = 2; // kernel 2x2
        conv.maxSeqLen  = 1; // stride=1, pad=0
        conv.inHeight   = 3;
        conv.inWidth    = 3;
        conv.weights    = { 1, 1, 1, 1 };
        conv.bias       = { 0 };
        spec.layers.push_back(conv);

        std::vector<uint8_t> bytes;
        NOX_EXPECT(NoxML::NativeSimdBackend::SaveToBytes(spec, bytes).ok);
        NoxML::ModelSpec loaded{};
        NOX_EXPECT(NoxML::NativeSimdBackend::LoadFromBytes(bytes, loaded).ok);

        NoxML::NativeSimdBackend backend(loaded);
        const float img[9] = { 1, 2, 3,  4, 5, 6,  7, 8, 9 };
        float out[4] = {};
        NoxML::EvalBatchRequest req{};
        req.batchSize     = 1;
        req.observations  = img;
        req.outContinuous = out;
        NOX_EXPECT(backend.EvaluateBatch(req).ok);
        // 2x2 sums: (1+2+4+5)=12, (2+3+5+6)=16, (4+5+7+8)=24, (5+6+8+9)=28
        NOX_EXPECT(Near(out[0], 12.0f) && Near(out[1], 16.0f) && Near(out[2], 24.0f) && Near(out[3], 28.0f));
    }
}

int main()
{
    TestSchemasAndHashing();
    TestSensorsAndActionMasks();
    TestMlpObsNormMaskAndSerialization();
    TestGruAndLstmRecurrentMemory();
    TestMultiHeadAttentionMaskedPool();
    TestEnvironmentManagerAndStaggeredDecisions();
#if defined(NOXML_HAS_TRAINING_BRIDGE) && NOXML_HAS_TRAINING_BRIDGE
    TestTcpAndSharedMemLoopback();
#else
    TestWithoutTraining();
#endif
    TestDemoRecorderRoundTrip();
    TestCInterfaceEndToEnd();
    TestConv2DLayer();

    if (g_failures == 0)
    {
        std::printf("NoxMLTest: all tests passed!\n");
        return 0;
    }
    std::fprintf(stderr, "NoxMLTest: %d failure(s)\n", g_failures);
    return 1;
}
