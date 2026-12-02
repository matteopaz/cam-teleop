// Run with the assets directory from the Menagerie revision named in panda.xml.
// Use the same pinned WASM engine as the browser: MJB files are version-specific.
import {readFile, writeFile} from 'node:fs/promises';
import {join} from 'node:path';
import {gzipSync} from 'node:zlib';
import loadMujoco from '@mujoco/mujoco';

const assetDir = process.argv[2];
if (!assetDir) throw new Error('Usage: node playground/panda/build.mjs /path/to/franka_emika_panda/assets');
const xml = await readFile(new URL('./panda.xml', import.meta.url), 'utf8');
const mj = await loadMujoco();
const vfs = new mj.MjVFS();
for (const [, file] of xml.matchAll(/<mesh\b[^>]*\bfile="([^"]+)"/g)) {
  vfs.addBuffer(file, new Uint8Array(await readFile(join(assetDir, file))));
}
const model = mj.MjModel.from_xml_string(xml, vfs);
const packed = new mj.Uint8Buffer(Number(mj.mj_sizeModel(model)));
mj.mj_saveModel(model, null, packed);
await writeFile(new URL('./panda.mjb.gz', import.meta.url), gzipSync(packed.GetView(), {level: 9}));
packed.delete();
model.delete();
vfs.delete();
