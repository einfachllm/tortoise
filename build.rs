use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=cuda/kernels.cu");
    println!("cargo:rerun-if-changed=cuda/nemochonk.cu");
    println!("cargo:rerun-if-changed=cuda/muse.cu");
    println!("cargo:rerun-if-changed=cuda/kernels.h");
    println!("cargo:rerun-if-env-changed=TORTOISE_CUDA_ARCH");

    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let obj_path = out_dir.join("kernels.o");
    let nemo_obj_path = out_dir.join("nemochonk.o");
    let muse_obj_path = out_dir.join("muse.o");
    let lib_path = out_dir.join("libqwen4_kernels.a");

    let cuda_home = env::var("CUDA_HOME").unwrap_or_else(|_| "/usr/local/cuda".to_string());
    let nvcc = format!("{}/bin/nvcc", cuda_home);
    let default_arch = match env::var("CARGO_CFG_TARGET_ARCH").as_deref() {
        Ok("x86_64") => "sm_120",
        _ => "sm_121",
    };
    let cuda_arch = env::var("TORTOISE_CUDA_ARCH").unwrap_or_else(|_| default_arch.to_string());
    // Enable Blackwell architecture-specific MMA instructions (e.g. mxf8f6f4 block_scale) on sm_120/sm_121
    let gencode_arch = if cuda_arch == "sm_120" || cuda_arch == "sm_121" {
        format!("{}a", cuda_arch)
    } else {
        cuda_arch.clone()
    };
    let compute_arch = gencode_arch.replacen("sm_", "compute_", 1);
    let gencode_flag = format!("arch={},code={}", compute_arch, gencode_arch);

    // Compile custom Blackwell CUDA kernels (sm_121 on GB10/aarch64, sm_120 on x86_64)
    let status = Command::new(&nvcc)
        .args([
            "-O3",
            "-gencode",
            &gencode_flag,
            "--use_fast_math",
            "-Xcompiler",
            "-fPIC,-O3",
            "-c",
            "cuda/kernels.cu",
            "-o",
        ])
        .arg(&obj_path)
        .status()
        .expect("failed to invoke nvcc");
    assert!(status.success(), "nvcc compilation of cuda/kernels.cu failed");

    let status = Command::new(&nvcc)
        .args([
            "-O3",
            "-gencode",
            &gencode_flag,
            "--use_fast_math",
            "-Xcompiler",
            "-fPIC,-O3",
            "-c",
            "cuda/nemochonk.cu",
            "-o",
        ])
        .arg(&nemo_obj_path)
        .status()
        .expect("failed to invoke nvcc for cuda/nemochonk.cu");
    assert!(status.success(), "nvcc compilation of cuda/nemochonk.cu failed");

    let status = Command::new(&nvcc)
        .args([
            "-O3",
            "-gencode",
            &gencode_flag,
            "--use_fast_math",
            "-Xcompiler",
            "-fPIC,-O3",
            "-c",
            "cuda/muse.cu",
            "-o",
        ])
        .arg(&muse_obj_path)
        .status()
        .expect("failed to invoke nvcc for cuda/muse.cu");
    assert!(status.success(), "nvcc compilation of cuda/muse.cu failed");

    let status = Command::new("ar")
        .args(["rcs"])
        .arg(&lib_path)
        .arg(&obj_path)
        .arg(&nemo_obj_path)
        .arg(&muse_obj_path)
        .status()
        .expect("failed to invoke ar");
    assert!(status.success(), "ar failed to create libqwen4_kernels.a");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-search=native={}/lib64", cuda_home);
    println!("cargo:rustc-link-lib=static=qwen4_kernels");
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=cublas");
    println!("cargo:rustc-link-lib=dylib=cublasLt");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}
