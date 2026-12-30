use crate::store::{page_keys, shifted_page_keys};

#[test]
fn shifted_keys_causal() {
    let seed = [11, 17];
    let a = [1, 2, 3, 4, 5];
    let (diff_first, diff_next) = ([9, 2, 3, 4, 5], [1, 2, 3, 4, 9]);
    let plain = |t: &[u32]| page_keys(seed, &t[..4], 4);
    let shifted = |t: &[u32]| shifted_page_keys(seed, t, 4);
    assert_ne!(plain(&a), plain(&diff_first));
    assert_ne!(shifted(&a), shifted(&diff_first));
    assert_eq!(plain(&a), plain(&diff_next));
    assert_ne!(shifted(&a), shifted(&diff_next));
    assert!(shifted_page_keys(seed, &a[..4], 4).is_empty());
}

/// Saved pages and their folders are private to this user.
#[cfg(unix)]
#[test]
#[expect(clippy::disallowed_methods, reason = "scratch dir in OS temp dir")]
fn saved_pages_private() {
    use crate::store::{PageKey, PageStore};
    use std::fs;
    use std::os::unix::fs::PermissionsExt;
    use std::path::Path;
    let root = std::env::temp_dir().join(format!("tessera-kv-store-{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    let mut store = PageStore::open(&root, 1 << 20).unwrap();
    store.save(PageKey([7, 9]), &[1; 64]).unwrap();
    let mode = |p: &Path| fs::metadata(p).unwrap().permissions().mode() & 0o777;
    let first = |p: &Path| fs::read_dir(p).unwrap().next().unwrap().unwrap().path();
    let bucket = first(&root);
    let modes = (mode(&root), mode(&bucket), mode(&first(&bucket)));
    fs::remove_dir_all(&root).unwrap();
    assert_eq!(modes, (0o700, 0o700, 0o600));
}

#[test]
fn async_fifo_rollback() {
    use crate::remote::{AsyncIo, BulkIo};
    use crate::store::PageKey;
    use std::collections::HashMap;
    use std::io;
    use std::sync::{Arc, Barrier, Mutex};

    struct MockIo(Arc<Mutex<HashMap<u64, Vec<u8>>>>, Option<Arc<Barrier>>);
    impl BulkIo for MockIo {
        fn write_batch(&mut self, offs: &[u64], data: &[u8], stride: usize) -> io::Result<()> {
            if let Some(g) = self.1.take() {
                g.wait();
            }
            if data.contains(&0xEE) {
                return Err(io::Error::other("injected write error"));
            }
            let mut m = self.0.lock().unwrap();
            for (i, &o) in offs.iter().enumerate() {
                m.insert(o, data[i * stride..(i + 1) * stride].to_vec());
            }
            Ok(())
        }
        fn read_batch(&mut self, offs: &[u64], dst: &mut [u8], stride: usize) -> io::Result<()> {
            let m = self.0.lock().unwrap();
            for (i, &o) in offs.iter().enumerate() {
                dst[i * stride..(i + 1) * stride].copy_from_slice(&m[&o]);
            }
            Ok(())
        }
    }

    let mem = Arc::new(Mutex::new(HashMap::new()));
    let gate = Arc::new(Barrier::new(2));
    let io = AsyncIo::spawn(MockIo(Arc::clone(&mem), Some(Arc::clone(&gate))), 64).unwrap();
    let (k0, k1) = (PageKey([1, 2]), PageKey([3, 4]));
    io.enqueue_write(vec![0], vec![0x11; 16], 16, vec![(k0, 0)]);
    gate.wait();
    assert_eq!(io.read_sync(vec![0], 16).unwrap(), vec![0x11; 16]);
    io.enqueue_write(vec![16], vec![0xEE; 16], 16, vec![(k1, 1)]);
    assert_eq!(io.read_sync(vec![0], 16).unwrap(), vec![0x11; 16]);
    let (err, rb) = io.take_failures();
    assert!(err.is_some() && rb == vec![(k1, 1)]);
    io.enqueue_write(vec![32], vec![0x22; 16], 16, vec![(k1, 2)]);
    drop(io);
    assert_eq!(mem.lock().unwrap()[&32], vec![0x22; 16]);
}
