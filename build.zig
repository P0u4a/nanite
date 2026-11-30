const std = @import("std");

pub const Arch = enum { gemma4, lfm3, bonsai };

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.option(
        std.lang.Optimize,
        "optimize",
        "Prioritize performance, safety, or binary size (default: small)",
    ) orelse .small;
    const arch = b.option(
        Arch,
        "arch",
        "Target model architecture compiled into nanite (default: gemma4)",
    ) orelse .gemma4;

    const gguf_common = b.createModule(.{
        .root_source_file = b.path("src/gguf_common.zig"),
        .target = target,
        .optimize = optimize,
    });
    const wire = b.createModule(.{
        .root_source_file = b.path("src/wire.zig"),
        .target = target,
        .optimize = optimize,
    });
    const metal4_common = b.createModule(.{
        .root_source_file = b.path("src/metal4_common.zig"),
        .target = target,
        .optimize = optimize,
    });

    const arch_mod = b.createModule(.{
        .root_source_file = b.path(switch (arch) {
            .gemma4 => "src/arch/gemma4/arch.zig",
            .lfm3 => "src/arch/lfm3/arch.zig",
            .bonsai => "src/arch/bonsai/arch.zig",
        }),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    const prefix = b.createModule(.{
        .root_source_file = b.path("src/prefix.zig"),
        .target = target,
        .optimize = optimize,
    });
    arch_mod.addImport("prefix", prefix);
    arch_mod.addImport("gguf_common", gguf_common);
    arch_mod.addImport("wire", wire);
    arch_mod.addImport("metal4_common", metal4_common);

    const exe = b.addExecutable(.{
        .name = "nanite",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/main.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .single_threaded = true,
            .strip = optimize != .debug,
            .unwind_tables = if (optimize == .debug) .sync else .none,
        }),
    });

    exe.root_module.addImport("arch", arch_mod);
    exe.root_module.addImport("wire", wire);
    exe.root_module.linkFramework("Metal", .{});
    exe.root_module.linkFramework("Foundation", .{});
    exe.root_module.linkSystemLibrary("objc", .{});

    b.installArtifact(exe);

    const http_server = b.createModule(.{
        .root_source_file = b.path("src/http_server.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    const nnt1_client = b.createModule(.{
        .root_source_file = b.path("src/nnt1_client.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    nnt1_client.addImport("wire", wire);
    nnt1_client.addImport("http_server", http_server);

    const bridge_exe = b.addExecutable(.{
        .name = "nanite-openai",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/openai/main.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .strip = optimize != .debug,
            .unwind_tables = if (optimize == .debug) .sync else .none,
        }),
    });
    bridge_exe.root_module.addImport("wire", wire);
    bridge_exe.root_module.addImport("http_server", http_server);
    bridge_exe.root_module.addImport("nnt1_client", nnt1_client);
    b.installArtifact(bridge_exe);

    const run_cmd = b.addRunArtifact(exe);
    run_cmd.step.dependOn(b.getInstallStep());
    run_cmd.addPassthruArgs();

    const run_step = b.step("run", "Run nanite");
    run_step.dependOn(&run_cmd.step);

    const test_step = b.step("test", "Run wire, model protocol, and prefix tests");
    // Protocol tests are model-independent but exercise both renderer/parser modules.
    inline for (.{ "gemma4", "lfm3" }) |name| {
        const module = b.createModule(.{
            .root_source_file = b.path("src/arch/" ++ name ++ "/protocol.zig"),
            .target = target,
            .optimize = .debug,
            .link_libc = true,
        });
        module.addImport("wire", wire);
        module.addImport("gguf_common", gguf_common);
        test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = module })).step);
    }
    for ([_][]const u8{ "src/wire.zig", "src/prefix.zig", "src/arena.zig" }) |path| {
        const module = b.createModule(.{ .root_source_file = b.path(path), .target = target, .optimize = .debug });
        test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = module })).step);
    }
    const kv_pool_mod = b.createModule(.{
        .root_source_file = b.path("src/arch/lfm3/kv_pool.zig"),
        .target = target,
        .optimize = .debug,
        .link_libc = true,
    });
    kv_pool_mod.addImport("prefix", prefix);
    kv_pool_mod.addImport("gguf_common", gguf_common);
    kv_pool_mod.addImport("metal4_common", metal4_common);
    test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = kv_pool_mod })).step);

    const codec_test_mod = b.createModule(.{
        .root_source_file = b.path("src/openai/codec.zig"),
        .target = target,
        .optimize = .debug,
    });
    codec_test_mod.addImport("wire", wire);
    test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = codec_test_mod })).step);

    // Generic WebGPU / WASM runtime-dispatch control-plane target (gemma4 + lfm3 + bonsai)
    const wasm_target = b.resolveTargetQuery(.{
        .cpu_arch = .wasm32,
        .os_tag = .freestanding,
    });
    const wasm_gguf_common = b.createModule(.{
        .root_source_file = b.path("src/gguf_common.zig"),
        .target = wasm_target,
        .optimize = optimize,
    });
    const wasm_wire = b.createModule(.{
        .root_source_file = b.path("src/wire.zig"),
        .target = wasm_target,
        .optimize = optimize,
    });
    const wasm_prefix = b.createModule(.{
        .root_source_file = b.path("src/prefix.zig"),
        .target = wasm_target,
        .optimize = optimize,
    });
    const wasm_gemma4 = b.createModule(.{
        .root_source_file = b.path("src/arch/gemma4/arch.zig"),
        .target = wasm_target,
        .optimize = optimize,
    });
    wasm_gemma4.addImport("gguf_common", wasm_gguf_common);
    wasm_gemma4.addImport("wire", wasm_wire);
    const wasm_lfm3 = b.createModule(.{
        .root_source_file = b.path("src/arch/lfm3/arch.zig"),
        .target = wasm_target,
        .optimize = optimize,
    });
    wasm_lfm3.addImport("gguf_common", wasm_gguf_common);
    wasm_lfm3.addImport("wire", wasm_wire);
    const wasm_bonsai = b.createModule(.{
        .root_source_file = b.path("src/arch/bonsai/arch.zig"),
        .target = wasm_target,
        .optimize = optimize,
    });
    wasm_bonsai.addImport("gguf_common", wasm_gguf_common);
    wasm_bonsai.addImport("wire", wasm_wire);

    const wasm_root = b.createModule(.{
        .root_source_file = b.path("src/wasm/main.zig"),
        .target = wasm_target,
        .optimize = optimize,
        .single_threaded = true,
        .strip = optimize != .debug,
    });
    wasm_root.addImport("gguf_common", wasm_gguf_common);
    wasm_root.addImport("gemma4", wasm_gemma4);
    wasm_root.addImport("lfm3", wasm_lfm3);
    wasm_root.addImport("bonsai", wasm_bonsai);
    wasm_root.addImport("prefix", wasm_prefix);
    wasm_root.addImport("wire", wasm_wire);

    const wasm_exe = b.addExecutable(.{
        .name = "nanite",
        .root_module = wasm_root,
    });
    wasm_exe.entry = .disabled;
    wasm_exe.rdynamic = true;
    wasm_exe.initial_memory = 32 * 1024 * 1024;
    wasm_exe.max_memory = 256 * 1024 * 1024;
    wasm_exe.stack_size = 1 * 1024 * 1024;

    const install_wasm = b.addInstallArtifact(wasm_exe, .{
        .dest_dir = .{ .override = .{ .custom = "wasm" } },
    });
    const wasm_step = b.step("wasm", "Build generic Nanite WebGPU/WASM control-plane binary (zig-out/wasm/nanite.wasm)");
    wasm_step.dependOn(&install_wasm.step);

    // Host unit tests for bonsai protocol & generic wasm runtime dispatch
    const bonsai_proto_test = b.createModule(.{
        .root_source_file = b.path("src/arch/bonsai/protocol.zig"),
        .target = target,
        .optimize = .debug,
    });
    bonsai_proto_test.addImport("wire", wire);
    bonsai_proto_test.addImport("gguf_common", gguf_common);
    test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = bonsai_proto_test })).step);

    const gemma4_host_arch = b.createModule(.{
        .root_source_file = b.path("src/arch/gemma4/arch.zig"),
        .target = target,
        .optimize = .debug,
        .link_libc = true,
    });
    gemma4_host_arch.addImport("gguf_common", gguf_common);
    gemma4_host_arch.addImport("wire", wire);
    gemma4_host_arch.addImport("prefix", prefix);
    gemma4_host_arch.addImport("metal4_common", metal4_common);

    const lfm3_host_arch = b.createModule(.{
        .root_source_file = b.path("src/arch/lfm3/arch.zig"),
        .target = target,
        .optimize = .debug,
        .link_libc = true,
    });
    lfm3_host_arch.addImport("gguf_common", gguf_common);
    lfm3_host_arch.addImport("wire", wire);
    lfm3_host_arch.addImport("prefix", prefix);
    lfm3_host_arch.addImport("metal4_common", metal4_common);

    const bonsai_host_arch = b.createModule(.{
        .root_source_file = b.path("src/arch/bonsai/arch.zig"),
        .target = target,
        .optimize = .debug,
        .link_libc = true,
    });
    bonsai_host_arch.addImport("gguf_common", gguf_common);
    bonsai_host_arch.addImport("wire", wire);
    bonsai_host_arch.addImport("prefix", prefix);
    bonsai_host_arch.addImport("metal4_common", metal4_common);

    const wasm_host_test = b.createModule(.{
        .root_source_file = b.path("src/wasm/main.zig"),
        .target = target,
        .optimize = .debug,
    });
    wasm_host_test.addImport("gguf_common", gguf_common);
    wasm_host_test.addImport("gemma4", gemma4_host_arch);
    wasm_host_test.addImport("lfm3", lfm3_host_arch);
    wasm_host_test.addImport("bonsai", bonsai_host_arch);
    wasm_host_test.addImport("prefix", prefix);
    wasm_host_test.addImport("wire", wire);
    test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = wasm_host_test })).step);
}
