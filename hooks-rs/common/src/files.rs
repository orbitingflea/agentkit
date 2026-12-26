use std::error::Error;
use std::fmt;
use std::fs::{File, Metadata, OpenOptions};
use std::io::{self, Read};
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;

#[derive(Debug)]
struct NotRegularFile(String);

impl fmt::Display for NotRegularFile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} is not a regular file", self.0)
    }
}

impl Error for NotRegularFile {}

pub fn is_not_regular_file_error(err: &io::Error) -> bool {
    err.get_ref()
        .is_some_and(|inner| inner.is::<NotRegularFile>())
}

/// Opens a file without following a link at the end of its path and without waiting for a FIFO.
/// Anything but a regular file is an error.
pub fn open_regular(
    path: impl AsRef<Path>,
    options: &mut OpenOptions,
) -> io::Result<(File, Metadata)> {
    let path = path.as_ref();
    let file = options
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(path)?;
    let meta = file.metadata()?;
    if !meta.is_file() {
        return Err(io::Error::other(NotRegularFile(path.display().to_string())));
    }
    Ok((file, meta))
}

pub fn hex_encode(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

pub fn random_hex(num_bytes: usize) -> String {
    let mut buf = vec![0u8; num_bytes];
    File::open("/dev/urandom")
        .and_then(|mut f| f.read_exact(&mut buf))
        .expect("cannot read /dev/urandom");
    hex_encode(&buf)
}
