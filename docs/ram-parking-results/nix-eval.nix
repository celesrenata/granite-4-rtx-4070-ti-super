# Eval-only check of nixosModules.granite4Rtx (no build, no /etc/nixos).
# Usage: nix eval --impure --json --expr 'import ./docs/ram-parking-results/nix-eval.nix { flakeDir = toString ./.; }' ...
{ flakeDir }:
let
  flake = builtins.getFlake flakeDir;
  nixpkgs = flake.inputs.nixpkgs;
  mk = cfgExtra: nixpkgs.lib.nixosSystem {
    system = "x86_64-linux";
    modules = [
      flake.nixosModules.granite4Rtx
      ({ pkgs, ... }: {
        boot.loader.grub.enable = false;
        fileSystems."/" = { device = "none"; fsType = "tmpfs"; };
        system.stateVersion = "25.11";
        # stubs: the real packages are CUDA builds that are not needed to evaluate the unit
        services.granite4-rtx = { enable = true; package = pkgs.hello; enginePackage = pkgs.hello; } // cfgExtra;
      })
    ];
  };
  show = s: {
    environment = s.config.systemd.services.granite4-rtx.environment;
    LimitMEMLOCK = s.config.systemd.services.granite4-rtx.serviceConfig.LimitMEMLOCK or null;
    failedAssertions = map (a: a.message) (builtins.filter (a: !a.assertion) s.config.assertions);
  };
  deploy = {
    checkpoint = "/opt/granite4-rtx-4070-ti-super/ckpt";
    kv5 = true; sessions = 2; maxContext = 131072; kvPoolTokens = 131072;
    eagle = { head = "/opt/granite4-rtx-4070-ti-super/eagle/heads/r12.safetensors"; k = 4; draftKv = 4; };
    kvPark = { hostMiB = 12432; queueTimeoutSeconds = 900; queueMax = 32; };
  };
in {
  deploy = show (mk deploy);
  # configs that predate this branch: no kvPoolTokens, no kvPark
  defaultsServing = show (mk { checkpoint = "/ckpt"; });
  defaultsScaffold = show (mk { });
  # live generation 816 shape: kvPoolTokens set, maxContext 65536, parking off
  live816 = show (mk { checkpoint = "/ckpt"; kv5 = true; sessions = 2; maxContext = 65536; kvPoolTokens = 131072;
    eagle = { head = "/h.safetensors"; k = 4; draftKv = 4; }; });
  # negative checks
  poolTooSmall = show (mk { checkpoint = "/ckpt"; maxContext = 131072; kvPoolTokens = 65536; });
  parkNoCheckpoint = show (mk { kvPark.hostMiB = 100; });
}
