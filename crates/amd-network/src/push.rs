//! Exact scalar push ABIs of Linux nr_graph.cpp (mochizuki0323, MIT).
//! Composite fused blocks append these records, without adding alignment.
use bytemuck::{Pod, Zeroable};

macro_rules! push {
    ($name:ident, $bytes:literal, {$($field:ident: $ty:ty),* $(,)?}) => {
        #[repr(C)]
        #[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
        pub struct $name { $(pub $field: $ty),* }
        const _: () = assert!(std::mem::size_of::<$name>() == $bytes);
        impl $name {
            pub fn words(&self) -> &[u32] { bytemuck::cast_slice(std::slice::from_ref(self)) }
        }
    };
}
push!(Swin,80,{
    x_off:u32,o_off:u32,e_off:u32,ct_off:u32,qkv_off:u32,op_off:u32,b_off:u32,rs_off:u32,ars_off:u32,s_off:u32,
    rsd_off:u32,ard_off:u32,mid_off:u32,tiles_x:u32,tiles_y:u32,shift:i32,shift_y:i32,pool_off:u32,pool_tiles_x:u32,pool_tiles_y:u32,
});
push!(DownProjection,44,{
    w_off:u32,o_off:u32,otx:u32,raster:u32,crow:u32,rows:u32,mode:u32,writer_rows:u32,n:u32,clear_x:u32,clear_y:u32,
});
push!(Persist,32,{
    layers_off:u32,sync_off:u32,n_layers:u32,spin_limit:u32,total_windows:u32,df_off:u32,df_n0:u32,ds_off:u32,
});
push!(PersistRecord,96, {body:Swin,gx:u32,gy:u32,windows:u32,flag_base:u32});
push!(Gemm,84,{
    gd_off:u32,x_off:u32,r_off:u32,o_off:u32,d_off:u32,w_off:u32,g_off:u32,m:u32,n:u32,k:u32,p_off:u32,w:u32,
    otx:u32,raster:u32,crow:u32,rows:u32,ds_raster:u32,writer_rows:u32,clear_x:u32,clear_y:u32,remap:u32,
});
push!(QkvNorm,16,{src:u32,dst:u32,tokens:u32,scale_off:u32});
push!(DecoderUp,28,{src:u32,skip:u32,dst:u32,gain_off:u32,iw:u32,ow:u32,oh:u32});
push!(Repack,24,{src:u32,dst:u32,w:u32,h:u32,c:u32,inverse:u32});
push!(Ffwd,28,{x_off:u32,o_off:u32,a_off:u32,q0_off:u32,q2_off:u32,m:u32,c:u32});
push!(Pool,28,{x_off:u32,o_off:u32,tiles_x:u32,tiles_y:u32,otiles_x:u32,raster:u32,crow:u32});
push!(UpView,32,{x_off:u32,o_off:u32,m:u32,c:u32,w:u32,h:u32,rw:u32,rh:u32});
push!(Up,40,{p_off:u32,s_off:u32,o_off:u32,g_off:u32,tiles_x:u32,tiles_y:u32,itiles_x:u32,itiles_y:u32,mode:u32,stiles_x:u32});
push!(VitAttention,20,{x_off:u32,o_off:u32,tokens:u32,s_off:u32,mode:u32});
push!(ImageIn,124,{
    o_off:u32,w_off:u32,tiles_x:u32,w:u32,h:u32,slot:u32,gate:f32,bias_x:f32,bias_y:f32,scale_x:f32,scale_y:f32,post_x:f32,post_y:f32,
    uv_swap:u32,seed:u32,s434:f32,aux0:f32,aux1:f32,gate0:f32,gate1:f32,noise:f32,constant:f32,amp_b:f32,
    bslot:u32,lift_perm:u32,row_shift:u32,lift_tiled:u32,lift_t:u32,lift_neg:u32,source_w:u32,source_h:u32,
});
push!(ImageOut,52,{x_off:u32,w_off:u32,tiles_x:u32,w:u32,h:u32,gate:f32,src:f32,sw:u32,sh:u32,base0:u32,base1:u32,blend:f32,nr_intensity:f32});
push!(ImageTail,8,{w_off:u32,intensity:f32});
push!(PreImage,48,{lift:u32,source_w:u32,source_h:u32,seed:u32,style:f32,tone:f32,structure:f32,skin:f32,other:f32,noise:f32,constant:f32,noise_off:u32});
push!(Attention,44,{x_off:u32,o_off:u32,w_off:u32,b_off:u32,s_off:u32,c:u32,wins_x:u32,tiles_x:u32,tiles_y:u32,shift:i32,shift_y:i32});
push!(Noise,20,{off:u32,width:u32,height:u32,seed:u32,noise:f32});
push!(FusedPre,128,{body:Swin,image:PreImage});
push!(FusedPost,128,{body:Swin,up:Up,tail:ImageTail});
push!(FusedDown,124,{body:Swin,projection:DownProjection});
push!(FusedUp,124,{body:Swin,up:Up,weights:u32});

/// Append the tile-counter record index only to shaders built with that tail.
pub fn words_with_counter<T: Pod>(push: &T, counter: Option<u32>) -> Result<Vec<u32>, String> {
    let bytes = bytemuck::bytes_of(push);
    if !bytes.len().is_multiple_of(4) {
        return Err("AMD push is not scalar-aligned".into());
    }
    let mut words: Vec<u32> = bytes.as_chunks::<4>().0.iter().copied().map(u32::from_ne_bytes).collect();
    if let Some(counter) = counter {
        words.push(counter);
    }
    if words.len() > 32 {
        return Err("AMD push exceeds the 128-byte contract".into());
    }
    Ok(words)
}
