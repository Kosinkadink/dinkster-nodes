// Exercise the real frontend importer with a Python-serialized RTX catalog.
import assert from 'node:assert/strict'
import fs from 'node:fs'
import path from 'node:path'
import { pathToFileURL } from 'node:url'

const [frontend, catalogPath, sourcePath, url, output] = process.argv.slice(2)
if (!output) throw new Error('Usage: node check_nvidia_rtx_import.mjs FRONTEND CATALOG FULL_WORKFLOW URL OUTPUT')
const { chromium } = await import(pathToFileURL(path.resolve(frontend, 'packages/e2e/node_modules/@playwright/test/index.mjs')))
const catalog = JSON.parse(fs.readFileSync(catalogPath, 'utf8'))
catalog.dinkster = { version: 'fixture', schemaWire: 2 }
const source = JSON.parse(fs.readFileSync(sourcePath, 'utf8'))
fs.mkdirSync(output, { recursive: true })
const browser = await chromium.launch({ headless: true, executablePath: process.env.CHROMIUM_PATH })
try {
  const page = await browser.newPage({ viewport: { width: 1600, height: 1100 }, colorScheme: 'dark' })
  await page.route('**/api/**', r => r.fulfill({ status: 404, json: { error: 'isolated fixture' } }))
  await page.route('**/api/nodes*', r => r.fulfill({ json: catalog }))
  await page.route('**/replacements/index.json', r => r.fulfill({ json: { schemaVersion: 1, items: [] } }))
  await page.routeWebSocket('**/api/events?*', () => {})
  await page.goto(url)
  await page.waitForFunction(() => window.__dinksterTest?.app.backends.get()[0]?.registry.get()?.schemas.size === 3, {}, { timeout: 30000 })
  for (const branch of ['multiplier', 'dimensions-timestep']) {
    for (const encoding of ['named', 'positional']) {
      const workflow = structuredClone(source)
      const alternate = branch === 'dimensions-timestep'
      const up = workflow.nodes.find(n => n.type === 'RTXVideoSuperResolution')
      const fg = workflow.nodes.find(n => n.type === 'RTXVideoFrameGeneration')
      const hdr = workflow.nodes.find(n => n.type === 'RTXTrueHDR')
      const pixelEncoding = alternate ? '10-bit RGB (RGB10A2)' : '8-bit RGB'
      const upValues = alternate
        ? { resize_type: 'target dimensions', 'resize_type.width': 1536, 'resize_type.height': 864, quality: 'HIGH', strength: 0.67, image_encoding: pixelEncoding }
        : { resize_type: 'scale by multiplier', 'resize_type.scale': 1.63, quality: 'DEBLUR_HIGH', strength: 0.41, image_encoding: pixelEncoding }
      const fgValues = alternate
        ? { generation_type: 'specific timestep', 'generation_type.timestep': 0.37, mode: 'HIGH', automatic_shot_change_detection: false, shot_change: true, image_encoding: pixelEncoding }
        : { generation_type: 'frame rate multiplier', 'generation_type.multiplier': 5, mode: 'LOW', automatic_shot_change_detection: true, shot_change: false, image_encoding: pixelEncoding }
      const hdrValues = { contrast: 123, saturation: 87, middle_gray: 43, luminance: 900, debanding: false, output_colorspace: 'HDR PQ' }
      for (const [node, values] of [[up, upValues], [fg, fgValues], [hdr, hdrValues]]) {
        node.widgets_values = Object.values(values)
        if (encoding === 'named') node.widgets_values_named = values
        else delete node.widgets_values_named
      }
      // A linked multiplier overrides its saved literal. Test literals here;
      // the unchanged full workflow below independently covers that link.
      fg.inputs = fg.inputs.filter(i => i.name !== 'generation_type.multiplier')
      workflow.links = workflow.links.filter(l => l[0] !== 17)
      const result = await page.evaluate(async text => {
        const app = window.__dinksterTest.app
        const ok = await app.importWorkflowFile(new File([text], 'rtx-settings.json', { type: 'application/json' }))
        return { ok, doc: app.activeTab().store.doc }
      }, JSON.stringify(workflow))
      fs.writeFileSync(path.join(output, `${branch}-${encoding}.json`), JSON.stringify(result, null, 2))
      assert.equal(result.ok, true)
      const graph = result.doc.graphs[result.doc.root]
      for (const [original, type, values, choice] of [
        [up, 'super_resolution', upValues, 'resize_type'],
        [fg, 'frame_generation', fgValues, 'generation_type'],
        [hdr, 'hdr', hdrValues, undefined],
      ]) {
        const id = `n${original.id}`
        const node = graph.nodes[id]
        assert.equal(node.type, `dinkster.nvidia.rtx.${type}`)
        assert.deepEqual(node.values, Object.fromEntries(Object.entries(values).filter(([key]) => key !== choice)))
        assert.deepEqual(node.dynamic, choice ? { [choice]: { selected: values[choice] } } : undefined)
        assert(Object.values(graph.links).some(link => link.to.node === id && link.to.port === 'images'))
        if (encoding === 'named') {
          await page.evaluate(id => {
            const renderer = window.__dinksterTest.renderer
            const placed = renderer.getScene().nodes.find(n => n.id === id)
            renderer.setViewport({ x: 350 - placed.x, y: 150 - placed.y, scale: 1 })
          }, id)
          await page.screenshot({ path: path.join(output, `${branch}-${type}.png`), clip: { x: 395, y: 230, width: 320, height: 340 } })
        }
      }
      console.log(`${branch}/${encoding}: settings, choices and image links preserved`)
    }
  }
  const doc = await page.evaluate(async text => {
    const app = window.__dinksterTest.app
    await app.importWorkflowFile(new File([text], 'original.json', { type: 'application/json' }))
    return app.activeTab().store.doc
  }, JSON.stringify(source))
  const fg = source.nodes.find(n => n.type === 'RTXVideoFrameGeneration')
  const graph = doc.graphs[doc.root]
  assert(Object.values(graph.links).some(link => link.to.node === `n${fg.id}` && link.to.port === 'generation_type.multiplier'))
  console.log('original full workflow: linked multiplier preserved')
} finally {
  await browser.close()
}
