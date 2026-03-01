{
  description = "MNIST AV1 generator + byte-level PyTorch sequence model";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  };

  outputs = { self, nixpkgs }:
    let
      systems = [ "aarch64-darwin" "x86_64-linux" ];
      forAllSystems = f:
        nixpkgs.lib.genAttrs systems (system: f {
          pkgs = import nixpkgs { inherit system; };
        });
    in {
      devShells = forAllSystems ({ pkgs }: {
        default = pkgs.mkShell {
          packages = [
            pkgs.cargo
            pkgs.rustc
            pkgs.ffmpeg-full
            (pkgs.python312.withPackages (ps: [
              ps.numpy
              ps.pandas
              ps.torch
              ps.pytest
              ps.rich
              ps.scikit-learn
              ps.tqdm
            ]))
          ];

          shellHook = ''
            export PYTORCH_ENABLE_MPS_FALLBACK=1
            export PYTHONPATH="$PWD/python:${PYTHONPATH:-}"
            alias gen-train='python -m av1seq.generate_dataset --split train --samples 200000 --seed 101 --output-dir data/raw/train'
            alias gen-val='python -m av1seq.generate_dataset --split val --samples 20000 --seed 102 --output-dir data/raw/val'
            alias gen-test='python -m av1seq.generate_dataset --split test --samples 20000 --seed 103 --output-dir data/raw/test'
            alias train-byte='python -m av1seq.train --train-manifest data/raw/train/manifest.csv --val-manifest data/raw/val/manifest.csv --out-dir runs/byteformer_v1 --device cpu'
            alias eval-byte='python -m av1seq.eval --checkpoint runs/byteformer_v1/best.pt --test-manifest data/raw/test/manifest.csv --device cpu'
            alias predict-byte='python -m av1seq.predict --checkpoint runs/byteformer_v1/best.pt --input out/sample_0001_123_1fps_1s_0001kbps.webm --device cpu'
          '';
        };
      });
    };
}
