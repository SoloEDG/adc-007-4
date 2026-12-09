export type Stage = { id: string; device: number; computeMs: number; activationMb: number }
export type BubbleRun = { makespanMs: number; throughput: number; idleMs: number[]; tailIdleMs: number[]; activationEstimateMb: number; timeline: Array<{ microbatch: number; stage: number; start: number; end: number }> }

export const baselineStages: Stage[] = [
  { id: 'Embed', device: 0, computeMs: 2.4, activationMb: 180 },
  { id: 'Block A', device: 1, computeMs: 3.1, activationMb: 260 },
  { id: 'Block B', device: 2, computeMs: 2.7, activationMb: 240 },
  { id: 'Head', device: 3, computeMs: 1.8, activationMb: 90 },
]

export function simulatePipeline(stages = baselineStages, microbatches = 4): BubbleRun {
  if (!stages.length || !Number.isInteger(microbatches) || microbatches < 1 || stages.some(s => !Number.isFinite(s.computeMs) || s.computeMs <= 0 || !Number.isInteger(s.device) || s.device < 0 || !Number.isFinite(s.activationMb) || s.activationMb < 0)) throw new Error('pipeline requires stages and microbatches')
  const available = stages.map(() => 0)
  const timeline: BubbleRun['timeline'] = []
  const deviceAvailable = new Map<number, number>()
  const lastEnd = stages.map(() => 0)
  for (let batch = 0; batch < microbatches; batch += 1) {
    let dependency = 0
    for (let stage = 0; stage < stages.length; stage += 1) {
      const start = Math.max(dependency, available[stage], deviceAvailable.get(stages[stage].device) ?? 0)
      const end = start + stages[stage].computeMs
      if (!Number.isFinite(end) || end <= start) throw new Error('simulated time exceeds finite precision')
      timeline.push({ microbatch: batch, stage, start, end })
      available[stage] = end
      dependency = end
      deviceAvailable.set(stages[stage].device, end)
      lastEnd[stage] = end
    }
  }
  const makespanMs = Math.max(...available)
  const busyMs = stages.map((stage, index) => timeline.filter((event) => event.stage === index).reduce((sum, event) => sum + event.end - event.start, 0))
  const idleMs = busyMs.map((busy, index) => Math.max(0, makespanMs - busy))
  const throughput = microbatches / makespanMs * 1000
  const activationEstimateMb = stages.reduce((sum, stage) => sum + stage.activationMb, 0) * Math.min(microbatches, stages.length)
  if (![throughput, activationEstimateMb].every(Number.isFinite)) throw new Error('derived metric exceeds finite precision')
  return {
    makespanMs,
    throughput,
    idleMs,
    tailIdleMs: lastEnd.map(end => makespanMs - end),
    activationEstimateMb,
    timeline,
  }
}
