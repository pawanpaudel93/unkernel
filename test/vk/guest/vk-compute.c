// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 Pooya Parsa <pooya@pi0.io>
// kwvk compute test: a storage buffer of N uints doubled by a compute
// shader (double.comp), read back through mapped memory. (1) One submit, its
// fence waited: the data is in the mapping. (2) Two submits in flight, the
// later fence waited first, then the earlier one: the earlier reply's data
// does not replace the later one's. (3) A submit with a fence, then one
// without: the earlier fence's wait leaves the later submit's writes to be
// read, and vkQueueWaitIdle brings them. (4) A submit with a fence,
// vkQueueWaitIdle (its readback brings the data), the CPU's new values
// flushed (vkFlushMappedMemoryRanges; then again through vkUnmapMemory and
// a new vkMapMemory), then the old fence waited: its reply, no newer than
// the readback, does not replace the CPU's values. Where the ICD's
// vkQueueSubmit messages carry "read" (a host with vk/PROTOCOL.md's "Reads
// at submit"), the waits of (1) and (2) send no readBuffer; else (an older
// host) they do, counted in the ICD's KWVK_TRACE. KWVK_TEST_SUBMIT_READ=1
// (for a host known to offer submitRead) fails the test unless the submits
// carry "read". Exit 0 on success.
#include <unistd.h>

#include "vk-common.h"

#include "double_comp.h"

#define N 4096

static const char *trace_path = "/tmp/vk-compute.trace";
static int fails;

/* lines of the ICD's KWVK_TRACE (every message it sent) containing pat */
static int traced(const char *pat)
{
	FILE *f = fopen(trace_path, "r");
	if (!f)
		return -1;
	static char line[1 << 20];
	int n = 0;
	while (fgets(line, sizeof line, f))
		n += strstr(line, pat) != NULL;
	fclose(f);
	return n;
}

/* p[i] == m * (i + 1) for every i */
static void expect_times(const char *what, const uint32_t *p, uint32_t m)
{
	int bad = 0;
	for (uint32_t i = 0; i < N; i++)
		if (p[i] != m * (i + 1)) {
			if (bad < 5)
				fprintf(stderr, "vk-compute: %s: v[%u] = %u, want %u\n", what, i, p[i], m * (i + 1));
			bad++;
		}
	printf("vk-compute: %s: %s (%d of %d wrong)\n", what, bad ? "FAIL" : "ok", bad, N);
	fails += bad != 0;
}

static void expect(const char *what, int ok)
{
	printf("vk-compute: %s: %s\n", what, ok ? "ok" : "FAIL");
	fails += !ok;
}

static VkFence fence(struct ctx *c)
{
	VkFenceCreateInfo fci = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
	VkFence f;
	CHECK(vkCreateFence(c->dev, &fci, NULL, &f));
	return f;
}

static void submit(struct ctx *c, VkCommandBuffer cb, VkFence f)
{
	VkSubmitInfo si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cb};
	CHECK(vkQueueSubmit(c->queue, 1, &si, f));
}

static void fill(uint32_t *p)
{
	for (uint32_t i = 0; i < N; i++)
		p[i] = i + 1;
}

int main(void)
{
	setenv("KWVK_TRACE", trace_path, 1);
	struct ctx c;
	ctx_init(&c, "vk-compute");
	VkBuffer buf;
	VkDeviceMemory mem;
	host_buffer(&c, N * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &buf, &mem);
	uint32_t *p;
	CHECK(vkMapMemory(c.dev, mem, 0, VK_WHOLE_SIZE, 0, (void **)&p));
	fill(p);

	VkDescriptorSetLayoutBinding b = {.binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1,
		.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT};
	VkDescriptorSetLayoutCreateInfo lci = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 1, .pBindings = &b};
	VkDescriptorSetLayout dsl;
	CHECK(vkCreateDescriptorSetLayout(c.dev, &lci, NULL, &dsl));
	VkPipelineLayoutCreateInfo plci = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &dsl};
	VkPipelineLayout pl;
	CHECK(vkCreatePipelineLayout(c.dev, &plci, NULL, &pl));
	VkComputePipelineCreateInfo cpci = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
		.stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT,
			.module = shader(&c, spv_double_comp, sizeof spv_double_comp), .pName = "main"},
		.layout = pl};
	VkPipeline pipe;
	CHECK(vkCreateComputePipelines(c.dev, VK_NULL_HANDLE, 1, &cpci, NULL, &pipe));

	VkDescriptorPoolSize ps = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
	VkDescriptorPoolCreateInfo dpci = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 1, .poolSizeCount = 1, .pPoolSizes = &ps};
	VkDescriptorPool dp;
	CHECK(vkCreateDescriptorPool(c.dev, &dpci, NULL, &dp));
	VkDescriptorSetAllocateInfo dsai = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = dp,
		.descriptorSetCount = 1, .pSetLayouts = &dsl};
	VkDescriptorSet ds;
	CHECK(vkAllocateDescriptorSets(c.dev, &dsai, &ds));
	VkDescriptorBufferInfo bi = {buf, 0, VK_WHOLE_SIZE};
	VkWriteDescriptorSet w = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ds, .dstBinding = 0, .descriptorCount = 1,
		.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi};
	vkUpdateDescriptorSets(c.dev, 1, &w, 0, NULL);

	/* two command buffers, each doubling the buffer once */
	VkCommandPool pools[2];
	VkCommandBuffer cbs[2];
	for (int k = 0; k < 2; k++) {
		cbs[k] = begin_cmds(&c, &pools[k]);
		vkCmdBindPipeline(cbs[k], VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
		vkCmdBindDescriptorSets(cbs[k], VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, NULL);
		vkCmdDispatch(cbs[k], N / 64, 1, 1);
		CHECK(vkEndCommandBuffer(cbs[k]));
	}

	/* (1) one submit, its fence waited: the doubled values in the mapping
	 * (host-coherent memory: no invalidate needed) */
	const char *rb = "\"op\":\"readBuffer\"";
	int reads0 = traced(rb);
	VkFence f1 = fence(&c), f2 = fence(&c);
	submit(&c, cbs[0], f1);
	CHECK(vkWaitForFences(c.dev, 1, &f1, VK_TRUE, UINT64_MAX));
	expect_times("one submit, its fence waited", p, 2);
	int reads1 = traced(rb);
	int at_submit = traced("\"read\":[") > 0; /* the host offers reads at submit: the submit names them */
	printf("vk-compute: the GPU's writes came back %s (%d readBuffer requests at the wait)\n",
	       at_submit ? "in the submit's reply" : "by readBuffer (a host without submitRead)", reads1 - reads0);
	const char *want_read = getenv("KWVK_TEST_SUBMIT_READ");
	if (want_read && !strcmp(want_read, "1"))
		expect("KWVK_TEST_SUBMIT_READ=1: the submit names its reads", at_submit);
	expect("the wait's readBuffer requests: none with reads at submit, some without",
	       reads0 >= 0 && (at_submit ? reads1 == reads0 : reads1 > reads0));
	VkMappedMemoryRange r = {.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, .memory = mem, .size = VK_WHOLE_SIZE};
	CHECK(vkInvalidateMappedMemoryRanges(c.dev, 1, &r));
	expect_times("after vkInvalidateMappedMemoryRanges", p, 2);

	/* (2) two submits in flight on the buffer, the later fence waited
	 * first (x4); then the earlier one, whose reply holds x2: still x4 */
	fill(p);
	CHECK(vkResetFences(c.dev, 1, &f1));
	submit(&c, cbs[0], f1);
	submit(&c, cbs[1], f2);
	CHECK(vkWaitForFences(c.dev, 1, &f2, VK_TRUE, UINT64_MAX));
	expect_times("two submits in flight, the later fence waited first", p, 4);
	CHECK(vkWaitForFences(c.dev, 1, &f1, VK_TRUE, UINT64_MAX));
	expect_times("then the earlier fence: its older data does not come back", p, 4);
	int reads2 = traced(rb);
	expect("two submits in flight: readBuffer requests only without reads at submit", at_submit ? reads2 == reads1 : reads2 > reads1);

	/* (3) a submit with a fence, then one without: the earlier fence's
	 * reply leaves the later submit's mark, so the waits bring x4 */
	fill(p);
	CHECK(vkResetFences(c.dev, 1, &f1));
	submit(&c, cbs[0], f1);
	submit(&c, cbs[1], VK_NULL_HANDLE);
	CHECK(vkWaitForFences(c.dev, 1, &f1, VK_TRUE, UINT64_MAX));
	CHECK(vkQueueWaitIdle(c.queue));
	expect_times("a fenced submit, then one without, waited idle", p, 4);

	/* (4) a fenced submit, vkQueueWaitIdle (its readback brings x2), the
	 * CPU's x7 flushed, then the old fence: its reply, as old as the
	 * readback, leaves the CPU's values; again with the x5 sent by
	 * vkUnmapMemory and the memory mapped anew */
	for (int remap = 0; remap < 2; remap++) {
		uint32_t m = remap ? 5 : 7;
		fill(p);
		CHECK(vkResetFences(c.dev, 1, &f1));
		submit(&c, cbs[0], f1);
		CHECK(vkQueueWaitIdle(c.queue));
		expect_times(remap ? "a fenced submit waited idle (remap)" : "a fenced submit waited idle", p, 2);
		for (uint32_t i = 0; i < N; i++)
			p[i] = m * (i + 1);
		if (remap) {
			vkUnmapMemory(c.dev, mem);
			CHECK(vkMapMemory(c.dev, mem, 0, VK_WHOLE_SIZE, 0, (void **)&p));
		} else {
			CHECK(vkFlushMappedMemoryRanges(c.dev, 1, &r));
		}
		CHECK(vkWaitForFences(c.dev, 1, &f1, VK_TRUE, UINT64_MAX));
		expect_times(remap ? "then the CPU's values unmapped and mapped again, the old fence waited: kept"
				   : "then the CPU's values flushed, the old fence waited: kept",
			     p, m);
	}

	vkDestroyFence(c.dev, f1, NULL);
	vkDestroyFence(c.dev, f2, NULL);
	vkUnmapMemory(c.dev, mem);
	for (int k = 0; k < 2; k++)
		vkDestroyCommandPool(c.dev, pools[k], NULL);
	vkDestroyDescriptorPool(c.dev, dp, NULL);
	vkDestroyPipeline(c.dev, pipe, NULL);
	vkDestroyPipelineLayout(c.dev, pl, NULL);
	vkDestroyDescriptorSetLayout(c.dev, dsl, NULL);
	vkDestroyBuffer(c.dev, buf, NULL);
	vkFreeMemory(c.dev, mem, NULL);
	vkDestroyDevice(c.dev, NULL);
	vkDestroyInstance(c.inst, NULL);
	unlink(trace_path);
	printf("vk-compute: %s\n", fails ? "FAIL" : "ok");
	return fails ? 1 : 0;
}
