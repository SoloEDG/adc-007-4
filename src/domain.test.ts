import { test } from 'node:test'
import assert from 'node:assert/strict'
import { baselineStages, simulatePipeline } from './domain'

test('pipeline respects stage dependency and increasing microbatch count', () => {
  const small = simulatePipeline(baselineStages, 2)
  const larger = simulatePipeline(baselineStages, 6)
  for (let batch = 0; batch < 2; batch += 1) {
    const events = small.timeline.filter((item) => item.microbatch === batch)
    for (let index = 1; index < events.length; index += 1) assert.ok(events[index].start >= events[index - 1].end)
  }
  assert.ok(larger.makespanMs > small.makespanMs)
  assert.equal(larger.timeline.length, 24)
})

test('tail idle is measured after final completion and device sharing serializes', () => {
  const run = simulatePipeline()
  assert.equal(run.tailIdleMs.at(-1), 0)
  assert.ok(run.idleMs.at(-1)! > 0)
  const shared = simulatePipeline(baselineStages.map(s => ({ ...s, device: 0 })))
  assert.ok(shared.makespanMs > run.makespanMs)
  for (let i = 1; i < shared.timeline.length; i++) assert.ok(shared.timeline[i].start >= shared.timeline[i-1].end)
})
test('rejects invalid simulator inputs', () => {
  for (const n of [0, -1, 1.5, NaN]) assert.throws(() => simulatePipeline(baselineStages,n))
  assert.throws(() => simulatePipeline([{...baselineStages[0], computeMs: NaN}]))
})

test('rejects derived numerical overflow instead of exporting Infinity/NaN', () => {
  assert.throws(() => simulatePipeline([{id:'A',device:0,computeMs:Number.MAX_VALUE,activationMb:1}],2))
  assert.throws(() => simulatePipeline([{id:'A',device:0,computeMs:Number.MIN_VALUE,activationMb:1}],1))
  assert.throws(() => simulatePipeline([{id:'A',device:0,computeMs:1,activationMb:Number.MAX_VALUE},{id:'B',device:1,computeMs:1,activationMb:Number.MAX_VALUE}],2))
})
