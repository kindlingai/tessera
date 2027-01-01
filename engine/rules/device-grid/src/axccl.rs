//! Stream-ordered multi-card collectives over `libaxccl.so`.

use tessera_ax8860_rt::ccl::{
    AxCclComm, CclDType, ROOT_INFO_BYTES, check_peers, encode_peer, root_info,
};
use tessera_engine_comm::{Error as CommError, Transport};
use tessera_gpukit::ax8860::Context;
use tessera_gpukit::device::{Device, cached_context};
use tessera_mem::DType;
use tessera_resident::Error;
use tessera_run::Error as RunError;
use tessera_run::rank::{SliceOp, Sum};

fn err(msg: impl Into<String>) -> Error {
    Error::Plan(msg.into())
}

fn ccl_err(msg: String) -> RunError {
    RunError::Sums(Box::new(std::io::Error::other(msg)))
}

fn dtype(bf16: bool) -> CclDType {
    if bf16 { CclDType::Bf16 } else { CclDType::Fp32 }
}

/// Multi-card AXCCL collective runner for one host device.
struct AxCcl {
    ctx: Context,
    comm: AxCclComm,
}

impl AxCcl {
    fn open(ctx: &Context, boot: &mut dyn Transport) -> Result<Self, Error> {
        let drv = ctx.driver();
        let mine = encode_peer(drv).map_err(err)?;
        let peers = boot
            .exchange(&mine)
            .map_err(|e: CommError| err(e.to_string()))?;
        let (rank, ranks) = (boot.rank() as usize, boot.ranks() as usize);
        check_peers(mine, &peers, ranks).map_err(err)?;
        let token = if rank == 0 {
            root_info().map_err(err)?.to_vec()
        } else {
            vec![0u8; ROOT_INFO_BYTES]
        };
        let all = boot
            .exchange(&token)
            .map_err(|e: CommError| err(e.to_string()))?;
        let raw = all
            .first()
            .filter(|b| b.len() == ROOT_INFO_BYTES)
            .ok_or_else(|| err("axccl root info exchange failed"))?;
        let mut root = [0u8; ROOT_INFO_BYTES];
        root.copy_from_slice(raw);
        let comm = AxCclComm::init_rank(drv, &root, ranks, rank).map_err(err)?;
        Ok(Self {
            ctx: ctx.clone(),
            comm,
        })
    }

    fn run_allreduce(&self, from: u64, to: u64, len: usize, bf16: bool) -> Result<(), RunError> {
        if len == 0 {
            return Ok(());
        }
        let elem = if bf16 { 2 } else { 4 };
        if from != to {
            self.ctx
                .copy_d2d(to, from, len * elem)
                .map_err(|e| ccl_err(e.to_string()))?;
        }
        self.comm
            .all_reduce(self.ctx.driver(), to, to, len, dtype(bf16))
            .map_err(ccl_err)
    }

    fn run_gather(
        &self,
        from: u64,
        to: u64,
        part: usize,
        total: usize,
        rows: usize,
        bf16: bool,
    ) -> Result<bool, RunError> {
        if rows != 1 || total != part.saturating_mul(self.comm.world_size()) {
            return Ok(false);
        }
        if part == 0 {
            return Ok(true);
        }
        self.comm
            .all_gather(self.ctx.driver(), from, to, part, dtype(bf16))
            .map_err(ccl_err)?;
        Ok(true)
    }
}

impl Sum for AxCcl {
    fn sum(&mut self, from: u64, to: u64, len: usize, _wire: DType) -> Result<(), RunError> {
        self.run_allreduce(from, to, len, false)
    }

    fn sum_bf16(&mut self, from: u64, to: u64, len: usize, _wire: DType) -> Result<bool, RunError> {
        self.run_allreduce(from, to, len, true)?;
        Ok(true)
    }

    fn wire(&self) -> DType {
        DType::Bf16
    }

    fn gather(
        &mut self,
        from: u64,
        to: u64,
        part: usize,
        total: usize,
        rows: usize,
    ) -> Result<bool, RunError> {
        self.run_gather(from, to, part, total, rows, false)
    }

    fn gather_bf16(
        &mut self,
        from: u64,
        to: u64,
        part: usize,
        total: usize,
        rows: usize,
    ) -> Result<bool, RunError> {
        self.run_gather(from, to, part, total, rows, true)
    }

    fn reduce_scatter(&mut self, op: SliceOp) -> Result<bool, RunError> {
        if op.total != op.len.saturating_mul(self.comm.world_size()) {
            return Ok(false);
        }
        if op.len == 0 {
            return Ok(true);
        }
        self.comm
            .reduce_scatter(self.ctx.driver(), op.from, op.to, op.len, dtype(op.bf16))
            .map_err(ccl_err)?;
        Ok(true)
    }

    fn gather_rows(&mut self, op: SliceOp) -> Result<bool, RunError> {
        self.run_gather(op.from, op.to, op.len, op.total, 1, op.bf16)
    }

    fn check(&mut self) -> Result<(), RunError> {
        self.comm.check_async().map_err(ccl_err)
    }
}

/// Opens `AxCcl` on the process's cached NPU context.
pub fn open(boot: &mut dyn Transport) -> Result<Box<dyn Sum>, Error> {
    let ctx = cached_context::<Context>().map_err(|e| err(e.to_string()))?;
    Ok(Box::new(AxCcl::open(ctx, boot)?))
}
