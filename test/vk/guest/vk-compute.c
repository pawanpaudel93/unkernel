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
// carry "read". (5) A command buffer recorded once (no ONE_TIME_SUBMIT)
// and submitted four times, then recorded again with other push constants
// and dispatch size, then once more ONE_TIME_SUBMIT, then submitted after
// and before a one-time command buffer in one vkQueueSubmit (order kept):
// each result checked (wide.comp, push constant n); then a free, a pool
// reset and a pool destroy. Where the host keeps command lists
// (vk/PROTOCOL.md, "Command lists"), the later submits of a recording name
// its list, and a new begin, vkResetCommandBuffer, vkFreeCommandBuffers,
// vkResetCommandPool and vkDestroyCommandPool send a destroy of it; KWVK_TEST_CMD_LISTS=1 (for a host known to
// offer cmdLists) fails the test unless the trace shows that. Exit 0 on
// success.
#include <unistd.h>

#include "vk-common.h"

#include "double_comp.h"
#include "wide_comp.h"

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

/* command buffers of the trace's submits that name a kept list alone
 * ({"id":N}: no command sent) and that send a list to keep
 * ({"id":N,"cmds":[...]}) */
static void traced_lists(int *named, int *kept)
{
	*named = *kept = 0;
	FILE *f = fopen(trace_path, "r");
	if (!f)
		return;
	static char line[1 << 20];
	while (fgets(line, sizeof line, f)) {
		if (!strstr(line, "\"op\":\"vkQueueSubmit\",\"lists\":["))
			continue;
		for (const char *l = line; (l = strstr(l, "{\"id\":"));) {
			l += strlen("{\"id\":");
			while (*l >= '0' && *l <= '9')
				l++;
			if (*l == '}')
				++*named;
			else if (!strncmp(l, ",\"cmds\":[", 9))
				++*kept;
		}
	}
	fclose(f);
}

/* the id of the last list the trace's submits sent to keep (0: none) */
static uint32_t traced_last_kept(void)
{
	uint32_t last = 0;
	FILE *f = fopen(trace_path, "r");
	if (!f)
		return 0;
	static char line[1 << 20];
	while (fgets(line, sizeof line, f)) {
		if (!strstr(line, "\"op\":\"vkQueueSubmit\",\"lists\":["))
			continue;
		for (const char *l = line; (l = strstr(l, "{\"id\":"));) {
			char *e;
			unsigned long id = strtoul(l + strlen("{\"id\":"), &e, 10);
			l = e;
			if (!strncmp(e, ",\"cmds\":[", 9))
				last = (uint32_t)id;
		}
	}
	fclose(f);
	return last;
}

/* has the ICD sent a destroy of id? */
static int traced_destroyed(uint32_t id)
{
	int found = 0;
	FILE *f = fopen(trace_path, "r");
	if (!f)
		return 0;
	static char line[1 << 20];
	while (!found && fgets(line, sizeof line, f)) {
		const char *l = strstr(line, "{\"op\":\"destroy\",\"ids\":[");
		if (!l)
			continue;
		l += strlen("{\"op\":\"destroy\",\"ids\":[");
		for (char *e; *l && *l != ']'; l = *e == ',' ? e + 1 : e) {
			unsigned long v = strtoul(l, &e, 10);
			if (e == l)
				break;
			found |= v == id;
		}
	}
	fclose(f);
	return found;
}

static void expect(const char *what, int ok);

/* where the host keeps lists: the list last sent is destroyed by what `what` did */
static void expect_unlisted(int lists, uint32_t id, const char *what)
{
	char msg[160];
	snprintf(msg, sizeof msg, "%s destroys the list kept of it (id %u)", what, id);
	if (lists)
		expect(msg, id && traced_destroyed(id));
}

/* (5): wide.comp's pipeline, its set (the float buffer) and the mapping */
static struct wl {
	VkPipeline pipe;
	VkPipelineLayout pl;
	VkDescriptorSet ds;
	float *p;
} wl;
static const VkMemoryBarrier wl_barrier = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
	.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
	.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT};

/* records v[i] *= 2 for i < n, in `groups` workgroups of 512 */
static void list_record(VkCommandBuffer cb, VkCommandBufferUsageFlags flags, uint32_t n, uint32_t groups)
{
	VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = flags};
	CHECK(vkBeginCommandBuffer(cb, &bi));
	vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &wl_barrier, 0, NULL, 0, NULL);
	vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, wl.pipe);
	vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, wl.pl, 0, 1, &wl.ds, 0, NULL);
	vkCmdPushConstants(cb, wl.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &n);
	vkCmdDispatch(cb, groups, 1, 1);
	CHECK(vkEndCommandBuffer(cb));
}

/* v[i] == (i + 1) * lo for i < N / 2, (i + 1) * hi past it */
static void list_expect(const char *what, float lo, float hi)
{
	int bad = 0;
	for (uint32_t i = 0; i < N; i++)
		bad += wl.p[i] != (float)(i + 1) * (i < N / 2 ? lo : hi);
	printf("vk-compute: %s: %s (%d of %d wrong; v[0] %g, v[%u] %g)\n", what, bad ? "FAIL" : "ok", bad, N, wl.p[0], N - 1, wl.p[N - 1]);
	fails += bad != 0;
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

	/* (5) command lists: wide.comp (v[i] *= 2 for i < n, n a push
	 * constant) on a float buffer of i + 1 */
	VkBuffer fbuf;
	VkDeviceMemory fmem;
	host_buffer(&c, N * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, &fbuf, &fmem);
	float *pf;
	CHECK(vkMapMemory(c.dev, fmem, 0, VK_WHOLE_SIZE, 0, (void **)&pf));
	for (uint32_t i = 0; i < N; i++)
		pf[i] = (float)(i + 1);
	VkPushConstantRange pcr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 4};
	VkPipelineLayoutCreateInfo wlci = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &dsl,
		.pushConstantRangeCount = 1, .pPushConstantRanges = &pcr};
	VkPipelineLayout wpl;
	CHECK(vkCreatePipelineLayout(c.dev, &wlci, NULL, &wpl));
	VkComputePipelineCreateInfo wci = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
		.stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT,
			.module = shader(&c, spv_wide_comp, sizeof spv_wide_comp), .pName = "main"},
		.layout = wpl};
	VkPipeline wide;
	CHECK(vkCreateComputePipelines(c.dev, VK_NULL_HANDLE, 1, &wci, NULL, &wide));
	VkDescriptorPool wdp;
	CHECK(vkCreateDescriptorPool(c.dev, &dpci, NULL, &wdp));
	dsai.descriptorPool = wdp;
	VkDescriptorSet wds;
	CHECK(vkAllocateDescriptorSets(c.dev, &dsai, &wds));
	VkDescriptorBufferInfo wbi = {fbuf, 0, VK_WHOLE_SIZE};
	w.dstSet = wds;
	w.pBufferInfo = &wbi;
	vkUpdateDescriptorSets(c.dev, 1, &w, 0, NULL);
	VkCommandPoolCreateInfo lpci = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
		.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, .queueFamilyIndex = 0};
	VkCommandPool lpool;
	CHECK(vkCreateCommandPool(c.dev, &lpci, NULL, &lpool));
	VkCommandBufferAllocateInfo lai = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = lpool,
		.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 3};
	VkCommandBuffer lcb[3]; /* the reused one, a one-time fill, a second reused one */
	CHECK(vkAllocateCommandBuffers(c.dev, &lai, lcb));
	wl = (struct wl){wide, wpl, wds, pf};
	int named0, kept0, named, kept;
	traced_lists(&named0, &kept0);
	list_record(lcb[0], 0, N / 2, N / 512); /* the first half doubled */
	for (int k = 0; k < 4; k++) {
		CHECK(vkResetFences(c.dev, 1, &f1));
		submit(&c, lcb[0], f1);
		CHECK(vkWaitForFences(c.dev, 1, &f1, VK_TRUE, UINT64_MAX));
	}
	list_expect("a command buffer recorded once, submitted 4 times", 16, 1);
	traced_lists(&named, &kept);
	int lists = kept > kept0; /* the host keeps command lists */
	printf("vk-compute: command lists %s (%d submits sent the list, %d named it)\n",
	       lists ? "kept by the host" : "not offered (an older host: commands sent every time)", kept - kept0, named - named0);
	const char *want_lists = getenv("KWVK_TEST_CMD_LISTS");
	if (want_lists && !strcmp(want_lists, "1"))
		expect("KWVK_TEST_CMD_LISTS=1: the host keeps command lists", lists);
	expect("4 submits of one recording: the list sent once, then named 3 times (or, without lists, neither)",
	       lists ? kept - kept0 == 1 && named - named0 == 3 : kept == kept0 && named == named0);
	/* recorded again (an implicit reset): other push constant and size */
	uint32_t kept_id = traced_last_kept();
	list_record(lcb[0], 0, N, N / 512 / 2); /* half the groups: the first half again */
	expect_unlisted(lists, kept_id, "vkBeginCommandBuffer of a recorded command buffer");
	submit(&c, lcb[0], VK_NULL_HANDLE);
	CHECK(vkQueueWaitIdle(c.queue));
	list_record(lcb[0], 0, N, N / 512); /* all of it */
	for (int k = 0; k < 2; k++)
		submit(&c, lcb[0], VK_NULL_HANDLE);
	CHECK(vkQueueWaitIdle(c.queue));
	list_expect("recorded again twice with other push constants and dispatch sizes", 128, 4);
	traced_lists(&named, &kept);
	expect("each new recording sent once, then named", lists ? kept - kept0 == 3 && named - named0 == 4 : kept == kept0 && named == named0);
	/* reset, then one-time: inline */
	kept_id = traced_last_kept();
	CHECK(vkResetCommandBuffer(lcb[0], 0));
	expect_unlisted(lists, kept_id, "vkResetCommandBuffer");
	list_record(lcb[0], VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, N, N / 512);
	submit(&c, lcb[0], VK_NULL_HANDLE);
	CHECK(vkQueueWaitIdle(c.queue));
	list_expect("reset, then recorded ONE_TIME_SUBMIT", 256, 8);
	traced_lists(&named, &kept);
	expect("a ONE_TIME_SUBMIT recording goes inline", lists ? kept - kept0 == 3 && named - named0 == 4 : 1);
	/* one submit: a one-time fill to 3.0 and the second reused buffer (the
	 * first half doubled), in both orders */
	union {
		float f;
		uint32_t u;
	} three = {.f = 3.0f};
	list_record(lcb[2], 0, N / 2, N / 512);
	for (int order = 0; order < 2; order++) {
		VkCommandBufferBeginInfo obi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
		CHECK(vkBeginCommandBuffer(lcb[1], &obi));
		vkCmdPipelineBarrier(lcb[1], VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &wl_barrier, 0, NULL, 0, NULL);
		/* the size, not VK_WHOLE_SIZE: hosts before the Command lists
		 * commits lose the device at a patterned VK_WHOLE_SIZE fill (the
		 * host check covers that one) */
		vkCmdFillBuffer(lcb[1], fbuf, 0, N * 4, three.u);
		CHECK(vkEndCommandBuffer(lcb[1]));
		VkCommandBuffer two[2] = {lcb[order ? 2 : 1], lcb[order ? 1 : 2]};
		VkSubmitInfo si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 2, .pCommandBuffers = two};
		CHECK(vkResetFences(c.dev, 1, &f1));
		CHECK(vkQueueSubmit(c.queue, 1, &si, f1));
		CHECK(vkWaitForFences(c.dev, 1, &f1, VK_TRUE, UINT64_MAX));
		int bad = 0;
		for (uint32_t i = 0; i < N; i++)
			bad += pf[i] != (order || i >= N / 2 ? 3.0f : 6.0f);
		printf("vk-compute: %s: %s (%d of %d wrong; v[0] %g)\n",
		       order ? "a kept list, then a one-time fill, in one submit" : "a one-time fill, then a kept list, in one submit", bad ? "FAIL" : "ok",
		       bad, N, pf[0]);
		fails += bad != 0;
	}
	traced_lists(&named, &kept);
	expect("the second reused buffer sent once, then named", lists ? kept - kept0 == 4 && named - named0 == 5 : 1);
	/* one submit that reads part of what it writes: the CPU's new values,
	 * a copy of the second quarter out, then a fill of the whole buffer. The
	 * fill's write range is flushed around the copy's read range, which was
	 * flushed already (before, inside, after): the copy sees the CPU's values */
	{
		VkBuffer cbuf;
		VkDeviceMemory cmem;
		host_buffer(&c, N * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, &cbuf, &cmem);
		float *pc;
		CHECK(vkMapMemory(c.dev, cmem, 0, VK_WHOLE_SIZE, 0, (void **)&pc));
		for (uint32_t i = 0; i < N; i++)
			pf[i] = (float)(i + 7);
		VkCommandBufferBeginInfo obi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
		CHECK(vkBeginCommandBuffer(lcb[1], &obi));
		VkBufferCopy q = {N, N, N}; /* bytes: floats N/4 .. N/2 */
		vkCmdCopyBuffer(lcb[1], fbuf, cbuf, 1, &q);
		vkCmdPipelineBarrier(lcb[1], VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &wl_barrier, 0, NULL, 0, NULL);
		vkCmdFillBuffer(lcb[1], fbuf, 0, N * 4, three.u);
		CHECK(vkEndCommandBuffer(lcb[1]));
		CHECK(vkResetFences(c.dev, 1, &f1));
		submit(&c, lcb[1], f1);
		CHECK(vkWaitForFences(c.dev, 1, &f1, VK_TRUE, UINT64_MAX));
		int bad = 0;
		for (uint32_t i = 0; i < N; i++)
			bad += pf[i] != 3.0f || (i >= N / 4 && i < N / 2 && pc[i] != (float)(i + 7));
		printf("vk-compute: a copy of part of a buffer, then a fill of all of it, in one submit: %s (%d of %d wrong; copied v[%u] %g)\n",
		       bad ? "FAIL" : "ok", bad, N, N / 4, pc[N / 4]);
		fails += bad != 0;
		vkUnmapMemory(c.dev, cmem);
		vkDestroyBuffer(c.dev, cbuf, NULL);
		vkFreeMemory(c.dev, cmem, NULL);
	}
	/* the other ends of a recording: a free, a pool reset, a pool destroy */
	kept_id = traced_last_kept();
	vkFreeCommandBuffers(c.dev, lpool, 1, &lcb[2]);
	expect_unlisted(lists, kept_id, "vkFreeCommandBuffers");
	list_record(lcb[0], 0, N, N / 512);
	submit(&c, lcb[0], VK_NULL_HANDLE);
	CHECK(vkQueueWaitIdle(c.queue));
	kept_id = traced_last_kept();
	CHECK(vkResetCommandPool(c.dev, lpool, 0));
	expect_unlisted(lists, kept_id, "vkResetCommandPool");
	list_record(lcb[0], 0, N, N / 512);
	submit(&c, lcb[0], VK_NULL_HANDLE);
	CHECK(vkQueueWaitIdle(c.queue));
	kept_id = traced_last_kept();
	vkDestroyCommandPool(c.dev, lpool, NULL);
	expect_unlisted(lists, kept_id, "vkDestroyCommandPool");
	vkUnmapMemory(c.dev, fmem);
	vkDestroyDescriptorPool(c.dev, wdp, NULL);
	vkDestroyPipeline(c.dev, wide, NULL);
	vkDestroyPipelineLayout(c.dev, wpl, NULL);
	vkDestroyShaderModule(c.dev, wci.stage.module, NULL);
	vkDestroyBuffer(c.dev, fbuf, NULL);
	vkFreeMemory(c.dev, fmem, NULL);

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
