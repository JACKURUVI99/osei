//! Tells the program where libtorch lives, so it runs without extra set-up.
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-env-changed=LIBTORCH");
    let lib = match std::env::var("LIBTORCH") {
        Ok(dir) => Some(format!("{dir}/lib")),
        Err(_) => Command::new("python3")
            .args(["-c", "import torch, os; print(os.path.join(os.path.dirname(torch.__file__), 'lib'))"])
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string()),
    };
    if let Some(lib) = lib.filter(|l| !l.is_empty()) {
        println!("cargo:rustc-link-arg=-Wl,-rpath,{lib}");
    }
}
