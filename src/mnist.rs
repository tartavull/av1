use anyhow::{Context, Result, bail};
use flate2::read::GzDecoder;
use rand::Rng;
use std::fs::{self, File};
use std::io;
use std::path::Path;

const MNIST_BASE_URL: &str = "https://storage.googleapis.com/cvdf-datasets/mnist";
const TRAIN_IMAGES_GZ: &str = "train-images-idx3-ubyte.gz";
const TRAIN_IMAGES: &str = "train-images-idx3-ubyte";
const TRAIN_LABELS_GZ: &str = "train-labels-idx1-ubyte.gz";
const TRAIN_LABELS: &str = "train-labels-idx1-ubyte";

pub struct MnistDataset {
    pub width: usize,
    pub height: usize,
    images_by_digit: [Vec<Vec<u8>>; 10],
}

impl MnistDataset {
    pub fn load_or_download(data_dir: &Path) -> Result<Self> {
        ensure_mnist_files(data_dir)?;
        Self::load_from_dir(data_dir)
    }

    fn load_from_dir(data_dir: &Path) -> Result<Self> {
        let labels_path = data_dir.join(TRAIN_LABELS);
        let images_path = data_dir.join(TRAIN_IMAGES);

        let labels = read_labels(&labels_path)?;
        let (height, width, images) = read_images(&images_path)?;

        if labels.len() != images.len() {
            bail!(
                "MNIST labels/images count mismatch: {} labels, {} images",
                labels.len(),
                images.len()
            );
        }

        let mut images_by_digit: [Vec<Vec<u8>>; 10] = std::array::from_fn(|_| Vec::new());

        for (label, image) in labels.into_iter().zip(images.into_iter()) {
            if label > 9 {
                bail!("MNIST label out of range: {label}");
            }
            images_by_digit[usize::from(label)].push(image);
        }

        for (digit, bucket) in images_by_digit.iter().enumerate() {
            if bucket.is_empty() {
                bail!("MNIST digit {digit} has no images");
            }
        }

        Ok(Self {
            width,
            height,
            images_by_digit,
        })
    }

    pub fn random_image_for_digit<'a, R>(&'a self, digit: u8, rng: &mut R) -> Result<&'a [u8]>
    where
        R: Rng + ?Sized,
    {
        if digit > 9 {
            bail!("digit out of range: {digit}");
        }

        let bucket = &self.images_by_digit[usize::from(digit)];
        if bucket.is_empty() {
            bail!("digit {digit} has no images");
        }

        let idx = rng.gen_range(0..bucket.len());
        Ok(&bucket[idx])
    }
}

fn ensure_mnist_files(data_dir: &Path) -> Result<()> {
    fs::create_dir_all(data_dir)
        .with_context(|| format!("failed to create MNIST dir {}", data_dir.display()))?;

    let files = [
        (TRAIN_IMAGES_GZ, TRAIN_IMAGES),
        (TRAIN_LABELS_GZ, TRAIN_LABELS),
    ];

    for (gz_name, raw_name) in files {
        let raw_path = data_dir.join(raw_name);
        if raw_path.exists() {
            continue;
        }

        let gz_path = data_dir.join(gz_name);
        if !gz_path.exists() {
            let url = format!("{MNIST_BASE_URL}/{gz_name}");
            download_file(&url, &gz_path)?;
        }

        decompress_gzip(&gz_path, &raw_path)?;
    }

    Ok(())
}

fn download_file(url: &str, out_path: &Path) -> Result<()> {
    let mut response = reqwest::blocking::get(url)
        .with_context(|| format!("failed to download {url}"))?
        .error_for_status()
        .with_context(|| format!("HTTP error while downloading {url}"))?;

    let mut out = File::create(out_path)
        .with_context(|| format!("failed to create {}", out_path.display()))?;

    io::copy(&mut response, &mut out)
        .with_context(|| format!("failed writing {}", out_path.display()))?;

    Ok(())
}

fn decompress_gzip(gz_path: &Path, out_path: &Path) -> Result<()> {
    let gz_file =
        File::open(gz_path).with_context(|| format!("failed to open {}", gz_path.display()))?;
    let mut decoder = GzDecoder::new(gz_file);

    let mut out = File::create(out_path)
        .with_context(|| format!("failed to create {}", out_path.display()))?;

    io::copy(&mut decoder, &mut out)
        .with_context(|| format!("failed to decompress {}", gz_path.display()))?;

    Ok(())
}

fn read_labels(path: &Path) -> Result<Vec<u8>> {
    let bytes = fs::read(path).with_context(|| format!("failed to read {}", path.display()))?;

    if bytes.len() < 8 {
        bail!("labels file too short: {}", path.display());
    }

    let magic = read_be_u32(&bytes[0..4])?;
    if magic != 2049 {
        bail!("invalid labels magic {magic} in {}", path.display());
    }

    let item_count = usize::try_from(read_be_u32(&bytes[4..8])?)?;
    let payload_len = bytes.len().saturating_sub(8);
    if payload_len != item_count {
        bail!(
            "labels payload mismatch in {}: header {}, actual {}",
            path.display(),
            item_count,
            payload_len
        );
    }

    Ok(bytes[8..].to_vec())
}

fn read_images(path: &Path) -> Result<(usize, usize, Vec<Vec<u8>>)> {
    let bytes = fs::read(path).with_context(|| format!("failed to read {}", path.display()))?;

    if bytes.len() < 16 {
        bail!("images file too short: {}", path.display());
    }

    let magic = read_be_u32(&bytes[0..4])?;
    if magic != 2051 {
        bail!("invalid images magic {magic} in {}", path.display());
    }

    let item_count = usize::try_from(read_be_u32(&bytes[4..8])?)?;
    let rows = usize::try_from(read_be_u32(&bytes[8..12])?)?;
    let cols = usize::try_from(read_be_u32(&bytes[12..16])?)?;

    let pixels_per_image = rows
        .checked_mul(cols)
        .context("image dimensions overflow")?;
    let total_pixels = item_count
        .checked_mul(pixels_per_image)
        .context("MNIST image count overflow")?;
    let expected_len = 16usize
        .checked_add(total_pixels)
        .context("MNIST expected length overflow")?;

    if bytes.len() != expected_len {
        bail!(
            "images payload mismatch in {}: expected {}, actual {}",
            path.display(),
            expected_len,
            bytes.len()
        );
    }

    let mut images = Vec::with_capacity(item_count);
    let mut offset = 16;

    for _ in 0..item_count {
        let end = offset + pixels_per_image;
        images.push(bytes[offset..end].to_vec());
        offset = end;
    }

    Ok((rows, cols, images))
}

fn read_be_u32(slice: &[u8]) -> Result<u32> {
    if slice.len() != 4 {
        bail!("expected 4-byte slice, got {}", slice.len());
    }

    let arr: [u8; 4] = slice
        .try_into()
        .context("failed converting slice to [u8; 4]")?;
    Ok(u32::from_be_bytes(arr))
}
