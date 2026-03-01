use anyhow::{Context, Result, bail};
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

#[derive(Clone, Copy, Debug)]
enum Av1Encoder {
    Libaom,
    Rav1e,
}

impl Av1Encoder {
    fn ffmpeg_name(self) -> &'static str {
        match self {
            Self::Libaom => "libaom-av1",
            Self::Rav1e => "rav1e",
        }
    }

    fn rate_control_args(self, bitrate_kbps: u32) -> Vec<String> {
        let bitrate_kbps = bitrate_kbps.max(1);
        match self {
            Self::Libaom => {
                let bufsize_kbps = bitrate_kbps.saturating_mul(2).max(1);
                vec![
                    "-b:v".to_string(),
                    format!("{bitrate_kbps}k"),
                    "-minrate".to_string(),
                    format!("{bitrate_kbps}k"),
                    "-maxrate".to_string(),
                    format!("{bitrate_kbps}k"),
                    "-bufsize".to_string(),
                    format!("{bufsize_kbps}k"),
                    "-cpu-used".to_string(),
                    "8".to_string(),
                    "-row-mt".to_string(),
                    "1".to_string(),
                ]
            }
            Self::Rav1e => vec![
                "-b:v".to_string(),
                format!("{bitrate_kbps}k"),
                "-speed".to_string(),
                "10".to_string(),
            ],
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct VideoPreset {
    pub fps: u32,
    pub seconds_per_digit: f32,
    pub bitrate_kbps: u32,
}

impl VideoPreset {
    pub fn frames_per_digit(&self) -> usize {
        let frames = (self.seconds_per_digit * self.fps as f32).round();
        frames.max(1.0) as usize
    }
}

pub fn write_av1_video(
    output_path: &Path,
    width: usize,
    height: usize,
    preset: &VideoPreset,
    digit_frames: &[Vec<u8>],
    frames_per_digit: usize,
) -> Result<()> {
    if width == 0 || height == 0 {
        bail!("video dimensions must be positive");
    }
    if preset.fps == 0 {
        bail!("fps must be > 0");
    }
    if frames_per_digit == 0 {
        bail!("frames_per_digit must be > 0");
    }

    let frame_len = width.checked_mul(height).context("frame size overflow")?;
    if digit_frames.iter().any(|frame| frame.len() != frame_len) {
        bail!("one or more digit frames have invalid byte length");
    }

    let encoder = detect_av1_encoder()?;
    let mut args = vec![
        "-y".to_string(),
        "-f".to_string(),
        "rawvideo".to_string(),
        "-pix_fmt".to_string(),
        "gray".to_string(),
        "-video_size".to_string(),
        format!("{width}x{height}"),
        "-framerate".to_string(),
        preset.fps.to_string(),
        "-i".to_string(),
        "-".to_string(),
        "-an".to_string(),
        "-c:v".to_string(),
        encoder.ffmpeg_name().to_string(),
        "-pix_fmt".to_string(),
        "yuv420p".to_string(),
    ];
    args.extend(encoder.rate_control_args(preset.bitrate_kbps));
    args.push(output_path.to_string_lossy().into_owned());

    let mut child = Command::new("ffmpeg")
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .with_context(|| "failed to launch ffmpeg. Install ffmpeg with AV1 encoders.")?;

    {
        let stdin = child
            .stdin
            .as_mut()
            .context("failed to open ffmpeg stdin pipe")?;
        for frame in digit_frames {
            for _ in 0..frames_per_digit {
                stdin.write_all(frame).context("failed to write frame")?;
            }
        }
    }

    let output = child
        .wait_with_output()
        .context("failed waiting for ffmpeg")?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        bail!("ffmpeg failed: {stderr}");
    }

    Ok(())
}

fn detect_av1_encoder() -> Result<Av1Encoder> {
    let output = Command::new("ffmpeg")
        .args(["-hide_banner", "-encoders"])
        .output()
        .with_context(|| "failed to run ffmpeg -hide_banner -encoders")?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        bail!("ffmpeg -encoders failed: {stderr}");
    }

    let mut encoders = String::from_utf8_lossy(&output.stdout).into_owned();
    encoders.push_str(&String::from_utf8_lossy(&output.stderr));

    if encoders.contains("libaom-av1") {
        return Ok(Av1Encoder::Libaom);
    }
    if encoders.contains("rav1e") {
        return Ok(Av1Encoder::Rav1e);
    }

    bail!("no AV1 ffmpeg encoder found (need libaom-av1 or rav1e)")
}
