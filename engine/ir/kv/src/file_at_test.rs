use crate::file_at::FileExt;
use std::io::ErrorKind;

#[test]
#[expect(
    clippy::disallowed_methods,
    reason = "a scratch file in the OS temp dir"
)]
fn positional_round_trip() {
    let path = std::env::temp_dir().join(format!("tessera-file-at-{}", std::process::id()));
    let data: Vec<u8> = (0..4096u32).map(|i| (i % 251) as u8).collect();
    std::fs::write(&path, &data).unwrap();
    let mut open = std::fs::OpenOptions::new();
    let file = open.read(true).write(true).open(&path).unwrap();
    let mut got = [0u8; 100];
    file.read_exact_at(&mut got, 1000).unwrap();
    assert_eq!(got[..], data[1000..1100]);
    file.write_all_at(&[7; 50], 2000).unwrap();
    file.read_exact_at(&mut got[..50], 2000).unwrap();
    assert_eq!(got[..50], [7; 50]);
    let err = file.read_exact_at(&mut got[..16], 4090).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::UnexpectedEof);
    let mut b0 = [0u8; 64];
    let mut b1 = [0u8; 128];
    let spans = [
        crate::uring_pool::SpanIo {
            file: &file,
            direct: None,
            at: 123,
            bytes: b0.len(),
            dst: b0.as_mut_ptr(),
        },
        crate::uring_pool::SpanIo {
            file: &file,
            direct: None,
            at: 3000,
            bytes: b1.len(),
            dst: b1.as_mut_ptr(),
        },
    ];
    if crate::uring_pool::try_read_batch(&spans).unwrap() {
        assert_eq!(b0[..], data[123..187]);
        assert_eq!(b1[..], data[3000..3128]);
    }
    std::fs::remove_file(path).unwrap();
}
