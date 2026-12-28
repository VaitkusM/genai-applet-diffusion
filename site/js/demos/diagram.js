// A schematic drawn with the same pieces as the two diagrams of the course
// page (js/pipeline.js), for mechanisms that are explained but not trained here.

import { t as tr } from '../i18n.js';
import { renderPipeline } from '../pipeline.js';
import { el, legend } from '../ui.js';

export default {
  options: { diagram: { default: 'controlnet', values: ['controlnet', 'imageprompt'] } },

  mount(body, options) {
    body.append(
      el('div', { class: 'pipeline-scroll', style: 'padding:0' }, renderPipeline(options.diagram, () => {}).root),
      legend([['var(--accent)', tr('demo.diagram.trainable')], ['var(--ink-3)', tr('demo.diagram.frozen')]]),
      el('div', { class: 'status' }, tr('demo.diagram.note')));
  },
};
