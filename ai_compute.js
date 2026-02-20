
// AI Compute Workload Module

let aiPipeline, matrixA, matrixB, matrixC, computeBindGroup;
const MATRIX_SIZE = 512; // Standard benchmark size for web-based AI tests

async function initCompute(device) {
  const size = MATRIX_SIZE * MATRIX_SIZE * 4;
  
  // Create high-speed storage buffers for AI math
  matrixA = device.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  matrixB = device.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  matrixC = device.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });

  const computeShader = device.createShaderModule({
    code: `
      @group(0) @binding(0) var<storage, read> A: array<f32>;
      @group(0) @binding(1) var<storage, read> B: array<f32>;
      @group(0) @binding(2) var<storage, read_write> C: array<f32>;

      @compute @workgroup_size(16, 16)
      fn main(@builtin(global_invocation_id) gid: vec3u) {
        if (gid.x >= ${MATRIX_SIZE}u || gid.y >= ${MATRIX_SIZE}u) { return; }
        
        var sum = 0.0;
        for (var k = 0u; k < ${MATRIX_SIZE}u; k++) {
          sum += A[gid.y * ${MATRIX_SIZE}u + k] * B[k * ${MATRIX_SIZE}u + gid.x];
        }
        C[gid.y * ${MATRIX_SIZE}u + gid.x] = sum;
      }
    `
  });

  aiPipeline = device.createComputePipeline({
    layout: 'auto',
    compute: { module: computeShader, entryPoint: 'main' }
  });

  computeBindGroup = device.createBindGroup({
    layout: aiPipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: matrixA } },
      { binding: 1, resource: { buffer: matrixB } },
      { binding: 2, resource: { buffer: matrixC } }
    ]
  });
}

function runAIWorkload(device) {
  const commandEncoder = device.createCommandEncoder();
  const passEncoder = commandEncoder.beginComputePass();
  passEncoder.setPipeline(aiPipeline);
  passEncoder.setBindGroup(0, computeBindGroup);

  const dispatchSize = Math.ceil(MATRIX_SIZE / 16);
  passEncoder.dispatchWorkgroups(dispatchSize, dispatchSize);
  passEncoder.end();
  device.queue.submit([commandEncoder.finish()]);
}

export { initCompute, runAIWorkload };
