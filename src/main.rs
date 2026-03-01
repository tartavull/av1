mod mnist;
mod video;

use anyhow::{Context, Result, bail};
use clap::Parser;
use mnist::MnistDataset;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::fs;
use std::path::PathBuf;
use video::{VideoPreset, write_av1_video};

const FIXED_FPS: u32 = 1;
const FIXED_SECONDS_PER_DIGIT: f32 = 1.0;
const FIXED_TARGET_BITRATE_KBPS: u32 = 1;

#[derive(Debug, Parser)]
#[command(
    about = "Generate tiny MNIST AV1 videos in fixed ultra-low-bitrate mode",
    version
)]
struct Cli {
    #[arg(long, default_value_t = 3)]
    digits_per_sample: usize,

    #[arg(long, default_value_t = 1)]
    samples: usize,

    #[arg(long, default_value = "mnist-data")]
    mnist_dir: PathBuf,

    #[arg(long, default_value = "out")]
    output_dir: PathBuf,

    #[arg(long)]
    seed: Option<u64>,

    #[arg(
        long,
        value_delimiter = ',',
        help = "Optional fixed sequence (e.g. --sequence 3,7,4). Reused for each sample."
    )]
    sequence: Vec<u8>,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    validate_cli(&cli)?;

    fs::create_dir_all(&cli.output_dir)
        .with_context(|| format!("failed to create {}", cli.output_dir.display()))?;

    let dataset = MnistDataset::load_or_download(&cli.mnist_dir)?;
    let mut rng = match cli.seed {
        Some(seed) => StdRng::seed_from_u64(seed),
        None => StdRng::from_entropy(),
    };

    let preset = VideoPreset {
        fps: FIXED_FPS,
        seconds_per_digit: FIXED_SECONDS_PER_DIGIT,
        bitrate_kbps: FIXED_TARGET_BITRATE_KBPS,
    };

    let frames_per_digit = preset.frames_per_digit();
    println!(
        "Fixed mode: {} fps, {} second per digit, {} kbps target, frame {}x{}",
        preset.fps, preset.seconds_per_digit, preset.bitrate_kbps, dataset.width, dataset.height
    );

    for sample_idx in 0..cli.samples {
        let sequence = sample_sequence(&cli, &mut rng);
        let sequence_label = sequence
            .iter()
            .map(u8::to_string)
            .collect::<Vec<String>>()
            .join("");

        let frames = sequence
            .iter()
            .map(|digit| {
                let source = dataset.random_image_for_digit(*digit, &mut rng)?;
                Ok(source.to_vec())
            })
            .collect::<Result<Vec<Vec<u8>>>>()?;

        let output_path = cli.output_dir.join(format!(
            "sample_{:04}_{sequence_label}_1fps_1s_0001kbps.webm",
            sample_idx + 1
        ));

        write_av1_video(
            &output_path,
            dataset.width,
            dataset.height,
            &preset,
            &frames,
            frames_per_digit,
        )?;

        println!(
            "sample {:04}: digits {:?} -> {}",
            sample_idx + 1,
            sequence,
            output_path.display()
        );
    }

    Ok(())
}

fn validate_cli(cli: &Cli) -> Result<()> {
    if cli.samples == 0 {
        bail!("--samples must be > 0");
    }
    if cli.sequence.is_empty() && cli.digits_per_sample == 0 {
        bail!("--digits-per-sample must be > 0 when --sequence is not provided");
    }
    if cli.sequence.iter().any(|digit| *digit > 9) {
        bail!("--sequence only allows digits 0-9");
    }

    Ok(())
}

fn sample_sequence<R>(cli: &Cli, rng: &mut R) -> Vec<u8>
where
    R: Rng + ?Sized,
{
    if !cli.sequence.is_empty() {
        return cli.sequence.clone();
    }

    (0..cli.digits_per_sample)
        .map(|_| rng.gen_range(0..=9))
        .collect()
}
