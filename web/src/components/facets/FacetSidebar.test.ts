import { shallowMount } from '@vue/test-utils'
import { describe, expect, it } from 'vitest'
import { routeLocationKey, routerKey } from 'vue-router'
import { i18n } from '@/i18n'
import FacetSidebar from './FacetSidebar.vue'
import AdoptionFacet from './AdoptionFacet.vue'
import SponsorFacet from './SponsorFacet.vue'
import YearsFacet from './YearsFacet.vue'

describe('filter visibility', () => {
  const storageKey = 'test:facets'

  function render(query = {}) {
    return shallowMount(FacetSidebar, {
      props: { allowed: ['years', 'adoption', 'sponsor'], storageKey },
      global: { plugins: [i18n], provide: { [routeLocationKey]: { query }, [routerKey]: {} } },
    })
  }

  it('shows every available filter on the first visit', () => {
    localStorage.removeItem(storageKey)
    const sidebar = render()
    for (const facet of [YearsFacet, AdoptionFacet, SponsorFacet]) {
      expect(sidebar.findComponent(facet).exists()).toBe(true)
    }
  })

  it('honours saved visibility choices and always shows an active filter', () => {
    localStorage.setItem(storageKey, JSON.stringify(['years']))
    const sidebar = render({ sponsor: 'CHE' })
    expect(sidebar.findComponent(YearsFacet).exists()).toBe(true)
    expect(sidebar.findComponent(AdoptionFacet).exists()).toBe(false)
    expect(sidebar.findComponent(SponsorFacet).exists()).toBe(true)
  })
})
